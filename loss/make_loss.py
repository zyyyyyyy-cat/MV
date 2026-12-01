import torch.nn.functional as F

from .center_loss import CenterLoss
from .triplet_loss import TripletLoss


def make_loss(cfg, num_classes):
    # The center loss of TransReID is not part of the objective. It is still
    # constructed because its random initialization advances the random number
    # generator, which keeps the data augmentation stream of the reported runs.
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=2048, use_gpu=True)
    # Soft-margin triplet loss with batch-hard mining
    triplet = TripletLoss()

    def loss_func(score, feat, target):
        id_loss = F.cross_entropy(score, target)
        tri_loss = triplet(feat, target)[0]
        return id_loss + tri_loss, id_loss, tri_loss

    return loss_func, center_criterion
