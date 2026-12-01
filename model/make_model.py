import torch
import torch.nn as nn

from .backbones.clip_text import CLIPTextEncoder, ViewPrompts
from .backbones.vit_pytorch import vit_base_clip


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)
    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


def load_clip_state_dict(path):
    """OpenAI releases CLIP as a TorchScript archive, for which torch.load
    returns a module; take its state dict."""
    obj = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(obj, nn.Module):
        obj = obj.state_dict()
    if 'visual.conv1.weight' not in obj or 'token_embedding.weight' not in obj:
        raise RuntimeError('{} is not an OpenAI CLIP checkpoint (ViT-B-16.pt)'.format(path))
    return obj


class build_transformer(nn.Module):
    """CLIP ViT-B/16 + BNNeck, with optional MPRC and TGVA.

    Training input is a list with one image batch per modality (in
    DATASETS.MODALITIES order); the batches are concatenated, so row i belongs
    to modality i // B. Retrieval uses the class-token feature before BNNeck.
    """

    def __init__(self, num_classes, cfg):
        super(build_transformer, self).__init__()
        self.in_planes = 768
        self.modalities = list(cfg.DATASETS.MODALITIES)
        self.mprc = cfg.MODEL.MPRC
        self.tgva = cfg.MODEL.TGVA
        if self.tgva and not self.mprc:
            raise ValueError('TGVA supervises the MPRC residuals; set MODEL.MPRC True')

        self.base = vit_base_clip(img_size=cfg.INPUT.SIZE_TRAIN, stride_size=cfg.MODEL.STRIDE_SIZE,
                                  drop_path_rate=cfg.MODEL.DROP_PATH, drop_rate=cfg.MODEL.DROP_OUT,
                                  attn_drop_rate=cfg.MODEL.ATT_DROP_RATE,
                                  num_modalities=len(self.modalities) if self.mprc else 0)
        clip_sd = load_clip_state_dict(cfg.MODEL.PRETRAIN_PATH)
        self.base.load_clip_visual(clip_sd)
        print('Loading pretrained model from {}'.format(cfg.MODEL.PRETRAIN_PATH))
        if self.mprc:
            print('MPRC: {} modality-specific residuals of shape {}'.format(
                len(self.modalities), tuple(self.base.pos_delta.shape[1:])))

        self.num_classes = num_classes
        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

        self.prompts = None
        if self.tgva:
            if len(cfg.MODEL.TGVA_MODALITY_WORDS) != len(self.modalities):
                raise ValueError('MODEL.TGVA_MODALITY_WORDS must have one word per entry of '
                                 'DATASETS.MODALITIES')
            if not list(cfg.DATASETS.AERIAL_CAMS):
                raise ValueError('TGVA needs DATASETS.AERIAL_CAMS to tell aerial from ground images')
            text = CLIPTextEncoder()
            text.load_clip(clip_sd)
            self.prompts = ViewPrompts(text, template=cfg.MODEL.TGVA_TEMPLATE,
                                       n_ctx=cfg.MODEL.TGVA_N_CTX,
                                       view_words=cfg.MODEL.TGVA_VIEW_WORDS,
                                       modality_words=cfg.MODEL.TGVA_MODALITY_WORDS)
            # CLIP's learned temperature exp(logit_scale), kept fixed
            self.register_buffer('logit_scale', clip_sd['logit_scale'].exp().float(), persistent=False)
            aerial = sorted(set(int(c) for c in cfg.DATASETS.AERIAL_CAMS))
            self.register_buffer('aerial_cams', torch.tensor(aerial).long(), persistent=False)
            print('TGVA: aerial cameras {} (zero-based), logit scale {:.2f}'.format(
                aerial, float(self.logit_scale)))

    def forward(self, x, camids=None, modality=None):
        if self.training:
            return self._forward_train(x, camids)
        return self._forward_test(x, modality)

    def _forward_train(self, imgs, camids):
        """imgs / camids: lists with one tensor per modality.

        Returns (cls_score, global_feat, tgva_inputs); tgva_inputs is None
        unless TGVA is enabled.
        """
        per_modality = imgs[0].shape[0]
        x = torch.cat(list(imgs), dim=0)
        modal = torch.arange(len(imgs), device=x.device).repeat_interleave(per_modality)
        # f^1: residuals enabled; used by the identity losses and for retrieval
        global_feat = self.base(
            x,
            modal_label=modal if self.mprc else None,
            # Only TGVA needs two simultaneous image-encoder graphs. Keep the
            # baseline and MPRC-only runs on their original fast path.
            checkpoint_blocks=self.tgva,
        )
        feat = self.bottleneck(global_feat)
        cls_score = self.classifier(feat)
        if not self.tgva:
            return cls_score, global_feat, None

        # f^0: the same images with the residuals disabled
        feat_before = self.base(x, modal_label=modal, use_residuals=False)
        cams = torch.cat([c.to(x.device) for c in camids], dim=0)
        tgva_inputs = {
            'feat_before': feat_before,
            # Identity row selection. It does not change any value; it keeps the
            # floating-point order of gradient accumulation of the implementation
            # used for the paper.
            'feat_after': global_feat[torch.arange(global_feat.shape[0], device=x.device)],
            'text': self.prompts(),
            'proj': self.base.clip_proj,
            'logit_scale': self.logit_scale,
            'modality': modal,
            'is_aerial': torch.isin(cams, self.aerial_cams.to(x.device)),
            'n_view': self.prompts.n_view,
        }
        return cls_score, global_feat, tgva_inputs

    def _forward_test(self, x, modality):
        """x: images of one modality; modality: its index in DATASETS.MODALITIES."""
        modal = None
        if self.mprc:
            if modality is None:
                raise ValueError('MPRC needs the modality index at test time')
            modal = torch.full((x.shape[0],), int(modality), dtype=torch.long, device=x.device)
        return self.base(x, modal_label=modal)

    def load_param(self, trained_path):
        """Load a checkpoint saved by train.py. The identity classifier is skipped."""
        param_dict = torch.load(trained_path, map_location='cpu')
        if 'state_dict' in param_dict:
            param_dict = param_dict['state_dict']
        own = self.state_dict()

        loaded, unexpected, mismatched = 0, [], []
        for k, v in param_dict.items():
            key = k.replace('module.', '')
            if 'classifier' in key:
                continue
            if key not in own:
                unexpected.append(key)
                continue
            if own[key].shape != v.shape:
                mismatched.append('{} {} vs {}'.format(key, tuple(v.shape), tuple(own[key].shape)))
                continue
            own[key].copy_(v)
            loaded += 1

        given = {k.replace('module.', '') for k in param_dict}
        missing = [k for k in own if k not in given and 'classifier' not in k]
        print('Loading trained model from {}: {} tensors loaded'.format(trained_path, loaded))
        if unexpected or mismatched or missing:
            raise RuntimeError(
                'checkpoint {} does not match the model built from this config '
                '(MODEL.MPRC / MODEL.TGVA). unexpected: {} mismatched: {} missing: {}'.format(
                    trained_path, unexpected[:6], mismatched[:6], missing[:6]))


def make_model(cfg, num_class):
    model = build_transformer(num_class, cfg)
    print('===========building transformer===========')
    return model
