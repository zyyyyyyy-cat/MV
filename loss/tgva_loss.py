"""TGVA loss.

Both forward passes of an image are projected into CLIP's joint space and
matched against all |M| x |V| text anchors with a softmax at CLIP's temperature.
Target assignment (the anchor of the image's own modality m):

                    residuals disabled (f^0)    residuals enabled (f^1)
    aerial image    t_{m, aerial}               t_{m, ground}
    ground image    t_{m, ground}               t_{m, ground}

Each of the four cells is the mean cross entropy over its viewpoint group
(an empty group contributes zero), and the TGVA loss is their sum.
"""

import torch.nn.functional as F

AERIAL, GROUND = 0, 1  # order of TGVA_VIEW_WORDS


def anchor_logits(feat, text, logit_scale):
    """[N, d] image features, [K, d] anchors -> [N, K] scaled cosine similarities."""
    feat = F.normalize(feat.float(), dim=-1)
    text = F.normalize(text.float(), dim=-1)
    return feat @ text.t() * logit_scale


def group_loss(feat, text, target, logit_scale):
    """C(S, b, v): mean of -log p(m_i, v) over one viewpoint group."""
    if feat.numel() == 0:
        return feat.new_zeros(())
    return F.cross_entropy(anchor_logits(feat, text, logit_scale), target)


def tgva_loss(feat_before, feat_after, text, proj, logit_scale, modality, is_aerial, n_view):
    """feat_before / feat_after: [N, D] features f^0 / f^1 of the same images.
    text: [|M| * |V|, d] anchors, row m * |V| + v. proj: [D, d] CLIP projection W.
    modality: [N] modality index. is_aerial: [N] bool."""
    def to_clip(f):
        return f.float() @ proj.float()

    groups = (
        (feat_before, is_aerial, AERIAL),
        (feat_after, is_aerial, GROUND),
        (feat_before, ~is_aerial, GROUND),
        (feat_after, ~is_aerial, GROUND),
    )
    total = 0.0
    for feat, sel, view in groups:
        target = modality[sel] * n_view + view
        total = total + group_loss(to_clip(feat[sel]), text, target, logit_scale)
    return total
