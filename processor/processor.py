import logging
import os
import time

import torch
import torch.nn as nn
from torch.cuda import amp

from loss.tgva_loss import tgva_loss
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval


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
                img = img.to(device)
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

    for epoch in range(1, epochs + 1):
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

            imgs = [img.to(device) for img in imgs]
            camids = [cam.to(device) for cam in camids]
            target = vid.to(device)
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

            torch.cuda.synchronize()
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
