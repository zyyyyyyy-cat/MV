import logging
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.cuda import amp

from loss.tgva_loss import tgva_loss
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval


def _load_training_checkpoint(path, device):
    """Load a full checkpoint across both old and new PyTorch defaults."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # PyTorch 1.12 does not expose the weights_only argument.
        return torch.load(path, map_location=device)


def _restore_rng_state(checkpoint):
    random.setstate(checkpoint['random_rng_state'])
    np.random.set_state(checkpoint['numpy_rng_state'])
    torch.set_rng_state(checkpoint['torch_rng_state'].cpu())
    if torch.cuda.is_available() and checkpoint.get('cuda_rng_state') is not None:
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng_state'])


def _save_training_checkpoint(path, epoch, model, center_criterion,
                              optimizer, optimizer_center, scaler):
    """Atomically replace the latest full-state checkpoint."""
    checkpoint = {
        'format_version': 1,
        'epoch': epoch,
        'model': model.state_dict(),
        'center_criterion': center_criterion.state_dict(),
        'optimizer': optimizer.state_dict(),
        'optimizer_center': optimizer_center.state_dict(),
        'scaler': scaler.state_dict(),
        'random_rng_state': random.getstate(),
        'numpy_rng_state': np.random.get_state(),
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp_path = path + '.tmp'
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def make_evaluator(cfg, logger):
    return R1_mAP_eval(max_rank=50, logger=logger, aerial_cams=cfg.DATASETS.AERIAL_CAMS,
                       modality_names=cfg.DATASETS.MODALITIES)


def evaluate(model, val_loaders, num_querys, evaluator, device, logger):
    """Encode the query and gallery images of every modality (the modality
    index selects the MPRC residuals), then evaluate any-to-any retrieval."""
    model.eval()
    evaluator.reset()
    for modality, (val_loader, num_query) in enumerate(zip(val_loaders, num_querys)):
        evaluator.set_query_num(modality, num_query)
        for img, pid, camid, modid in val_loader:
            with torch.no_grad():
                img = img.to(device, non_blocking=True)
                feat = model(img, modality=modality)
                evaluator.update((feat, pid, camid, modid), modality)
    evaluator.split_all()
    cmc, mAP, mINP = evaluator.compute()
    logger.info('mAP: {:.2%}'.format(mAP))
    for r in (1, 5, 10):
        logger.info('CMC curve, Rank-{:<2}: {:.2%}'.format(r, cmc[r - 1]))
    logger.info('mINP: {:.2%}'.format(mINP))
    return cmc, mAP, mINP


def do_train(cfg,
             model,
             center_criterion,
             train_loader,
             val_loaders,
             optimizer,
             optimizer_center,
             scheduler,
             loss_fn,
             num_querys):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD
    device = 'cuda'
    epochs = cfg.SOLVER.MAX_EPOCHS
    tgva_weight = cfg.SOLVER.TGVA_WEIGHT if cfg.MODEL.TGVA else 0.0

    logger = logging.getLogger('mvpr.train')
    logger.info('start training')
    model.to(device)

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    id_meter = AverageMeter()
    tri_meter = AverageMeter()
    tgva_meter = AverageMeter()
    evaluator = make_evaluator(cfg, logger)
    scaler = amp.GradScaler()
    start_epoch = 1

    if cfg.SOLVER.RESUME:
        resume_path = os.path.abspath(os.path.expanduser(cfg.SOLVER.RESUME))
        if not os.path.isfile(resume_path):
            raise FileNotFoundError('Resume checkpoint not found: {}'.format(resume_path))
        checkpoint = _load_training_checkpoint(resume_path, device)
        required = {'epoch', 'model', 'center_criterion', 'optimizer',
                    'optimizer_center', 'scaler', 'random_rng_state',
                    'numpy_rng_state', 'torch_rng_state'}
        missing = sorted(required.difference(checkpoint)) if isinstance(checkpoint, dict) else sorted(required)
        if missing:
            raise RuntimeError(
                '{} is not a full training checkpoint; missing keys: {}. '
                'Pure model files such as transformer_60.pth are for evaluation only.'
                .format(resume_path, missing))
        model.load_state_dict(checkpoint['model'])
        center_criterion.load_state_dict(checkpoint['center_criterion'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        optimizer_center.load_state_dict(checkpoint['optimizer_center'])
        scaler.load_state_dict(checkpoint['scaler'])
        _restore_rng_state(checkpoint)
        start_epoch = int(checkpoint['epoch']) + 1
        logger.info('Resumed full training state from {} at epoch {}; continuing with epoch {}'
                    .format(resume_path, checkpoint['epoch'], start_epoch))

    if start_epoch > epochs:
        logger.info('Checkpoint already reached epoch {} (MAX_EPOCHS={}); nothing to train.'
                    .format(start_epoch - 1, epochs))
        return

    for epoch in range(start_epoch, epochs + 1):
        start_time = time.time()
        for meter in (loss_meter, acc_meter, id_meter, tri_meter, tgva_meter):
            meter.reset()
        model.train()

        n_iter = 0
        for n_iter, (imgs, vid, camids) in enumerate(train_loader):
            # learning rate is scheduled per iteration
            scheduler.step_update((epoch - 1) * len(train_loader) + n_iter)

            optimizer.zero_grad()
            optimizer_center.zero_grad()

            imgs = [img.to(device, non_blocking=True) for img in imgs]
            camids = [cam.to(device, non_blocking=True) for cam in camids]
            target = vid.to(device, non_blocking=True)
            # the batch is modality-major, so every modality repeats the identity labels
            target_rep = target.repeat(len(imgs))

            with amp.autocast(enabled=True):
                cls_score, global_feat, tgva_inputs = model(imgs, camids)
                loss, id_loss, tri_loss = loss_fn(cls_score, global_feat, target_rep)
                if tgva_weight > 0:
                    loss_tgva = tgva_loss(**tgva_inputs)
                    loss = loss + tgva_weight * loss_tgva
                    tgva_meter.update(loss_tgva.item(), target_rep.shape[0])
                id_meter.update(id_loss.item(), target_rep.shape[0])
                tri_meter.update(tri_loss.item(), target_rep.shape[0])

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            acc = (cls_score.max(1)[1] == target_rep).float().mean()
            loss_meter.update(loss.item(), target.shape[0])
            acc_meter.update(acc, 1)

            if (n_iter + 1) % log_period == 0:
                lrs = [g['lr'] for g in optimizer.param_groups]
                logger.info(
                    'Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e} (pretrained {:.2e})'
                    .format(epoch, n_iter + 1, len(train_loader), loss_meter.avg, acc_meter.avg,
                            max(lrs), min(lrs)))
                msg = 'Epoch[{}] ID: {:.3f}, Triplet: {:.3f}'.format(epoch, id_meter.avg, tri_meter.avg)
                if tgva_weight > 0:
                    msg += ', TGVA: {:.3f}'.format(tgva_meter.avg)
                logger.info(msg)

        # Synchronize once so epoch timing includes all queued CUDA work
        # without forcing an extra CPU/GPU barrier on every iteration.
        torch.cuda.synchronize()
        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        logger.info('Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]'.format(
            epoch, time_per_batch, train_loader.batch_size / time_per_batch))

        if epoch % checkpoint_period == 0:
            torch.save(model.state_dict(),
                       os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))

        if epoch % eval_period == 0:
            logger.info('Validation Results - Epoch: {}'.format(epoch))
            evaluate(model, val_loaders, num_querys, evaluator, device, logger)
            torch.cuda.empty_cache()

        resume_checkpoint = os.path.join(cfg.OUTPUT_DIR, 'checkpoint_last.pth')
        _save_training_checkpoint(resume_checkpoint, epoch, model, center_criterion,
                                  optimizer, optimizer_center, scaler)
        logger.info('Saved resumable training checkpoint to {}'.format(resume_checkpoint))


def do_inference(cfg, model, val_loaders, num_querys):
    device = 'cuda'
    logger = logging.getLogger('mvpr.test')
    logger.info('Enter inferencing')

    if torch.cuda.device_count() > 1:
        print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
        model = nn.DataParallel(model)
    model.to(device)

    evaluator = make_evaluator(cfg, logger)
    logger.info('Validation Results')
    cmc, mAP, mINP = evaluate(model, val_loaders, num_querys, evaluator, device, logger)
    return cmc, mAP, mINP
