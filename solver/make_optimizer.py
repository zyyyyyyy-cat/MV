import torch


def make_optimizer(cfg, model, center_criterion):
    """Adam with two learning rates: PRETRAINED_LR for the pre-trained CLIP
    image encoder (`base.*`, including the projection W), BASE_LR for the newly
    introduced parameters (the zero-initialized MPRC residuals `base.pos_delta`,
    BNNeck, the identity classifier and the TGVA prompt vectors a_v, b_m, c_k).
    The CLIP text encoder is frozen and not optimized."""
    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        lr = cfg.SOLVER.BASE_LR
        weight_decay = cfg.SOLVER.WEIGHT_DECAY
        if key.startswith('base.') and 'pos_delta' not in key:
            lr = cfg.SOLVER.PRETRAINED_LR
        if 'bias' in key:
            weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

    optimizer = torch.optim.Adam(params)
    # Optimizer of the (unused) center loss, kept from TransReID
    optimizer_center = torch.optim.SGD(center_criterion.parameters(), lr=0.5)
    return optimizer, optimizer_center
