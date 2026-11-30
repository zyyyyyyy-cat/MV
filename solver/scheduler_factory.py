from .cosine_lr import CosineLRScheduler


def create_scheduler(cfg, optimizer, iters_per_epoch):
    """Linear warm-up over SOLVER.WARMUP_ITERS iterations followed by cosine
    decay, stepped every iteration. The warm-up start and the cosine floor are
    fractions of each parameter group's own peak learning rate."""
    peaks = [g['lr'] for g in optimizer.param_groups]
    lr_min = [v * cfg.SOLVER.LR_MIN_FACTOR for v in peaks]
    warmup_lr_init = [v * cfg.SOLVER.WARMUP_LR_FACTOR for v in peaks]

    return CosineLRScheduler(
        optimizer,
        t_initial=cfg.SOLVER.MAX_EPOCHS * iters_per_epoch,
        lr_min=lr_min,
        t_mul=1.,
        decay_rate=0.1,
        warmup_lr_init=warmup_lr_init,
        warmup_t=cfg.SOLVER.WARMUP_ITERS,
        cycle_limit=1,
        t_in_epochs=False,
    )
