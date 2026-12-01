import torch
import torchvision.transforms as T
from timm.data.random_erasing import RandomErasing
from torch.utils.data import DataLoader

from .bases import ImageDataset, ImageDatasetTest
from .sampler import PKMSampler
from .whu_mars import WHU_MARS


def train_collate_fn(batch):
    """-> list of [B, 3, H, W] image tensors (one per modality), [B] pids,
    list of [B] camera ids (one per modality)."""
    imgs_ls, pids, camids_ls = zip(*batch)
    num_modalities = len(imgs_ls[0])
    imgs = [torch.stack([sample[m] for sample in imgs_ls], dim=0) for m in range(num_modalities)]
    pids = torch.tensor(pids, dtype=torch.int64)
    camids = [torch.tensor([sample[m] for sample in camids_ls], dtype=torch.int64) for m in range(num_modalities)]
    return imgs, pids, camids


def val_collate_fn(batch):
    imgs, pids, camids, modids = zip(*batch)
    return torch.stack(imgs, dim=0), pids, camids, modids


def make_dataloader(cfg):
    train_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
        T.Pad(cfg.INPUT.PADDING),
        T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
    ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
    ])

    num_workers = cfg.DATALOADER.NUM_WORKERS
    modalities = list(cfg.DATASETS.MODALITIES)

    dataset = WHU_MARS(root=cfg.DATASETS.ROOT_DIR, subdir=cfg.DATASETS.SUBDIR,
                       modalities=modalities, protocol=cfg.DATASETS.PROTOCOL)

    train_set = ImageDataset(dataset.train, modalities=modalities, transform=train_transforms)
    num_classes = dataset.num_train_pids

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.SOLVER.IMS_PER_BATCH,
        sampler=PKMSampler(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE,
                           modalities=modalities),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=train_collate_fn,
    )

    # One evaluation loader per modality: its query images followed by its gallery images.
    val_loaders = []
    num_querys = []
    for modality in modalities:
        val_data = {modality: dataset.query.get(modality, []) + dataset.gallery.get(modality, [])}
        val_set = ImageDatasetTest(val_data, modality, val_transforms)
        val_loader = DataLoader(
            val_set,
            batch_size=cfg.TEST.IMS_PER_BATCH,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            collate_fn=val_collate_fn,
        )
        val_loaders.append(val_loader)
        num_querys.append(len(dataset.query.get(modality, [])))

    return train_loader, val_loaders, num_querys, num_classes
