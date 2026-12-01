"""Vision Transformer initialized from the CLIP ViT-B/16 image encoder, with the
modality-specific positional residuals of MPRC.

Adapted from TransReID (https://github.com/damo-cv/TransReID), which builds on
the timm Vision Transformer (Copyright 2020 Ross Wightman, Apache-2.0).
"""
import collections.abc as container_abcs
import math
from functools import partial
from itertools import repeat

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _ntuple(n):
    def parse(x):
        if isinstance(x, container_abcs.Iterable):
            return x
        return tuple(repeat(x, n))
    return parse


to_2tuple = _ntuple(2)


def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class QuickGELU(nn.Module):
    """The activation CLIP was trained with."""

    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """Image to Patch Embedding"""

    def __init__(self, img_size=224, patch_size=16, stride_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        stride_size_tuple = to_2tuple(stride_size)
        self.num_x = (img_size[1] - patch_size[1]) // stride_size_tuple[1] + 1
        self.num_y = (img_size[0] - patch_size[0]) // stride_size_tuple[0] + 1
        print('using stride: {}, and patch number is num_y{} * num_x{}'.format(stride_size, self.num_y, self.num_x))
        num_patches = self.num_x * self.num_y
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride_size)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class VisionTransformer(nn.Module):
    """ViT encoder with optional MPRC residuals.

    With num_modalities > 0, the learnable residual tensor Delta (`pos_delta`,
    shape [M, L, 1, N+1, D]) holds the residual Delta_m^l of modality m for
    block l = 1..L (stored zero-based along the second axis). The input of
    block l is Z_l = H_{l-1} + B_m^l with the adjacent difference
    B_m^l = Delta_m^l - Delta_m^{l-1} and Delta_m^0 = 0, where H_0 is the
    output of ln_pre. The explicit additions up to block l therefore sum to
    Delta_m^l. Delta is zero-initialized, which leaves the pre-trained encoder
    mapping unchanged at the start of training.
    """

    def __init__(self, img_size=224, patch_size=16, stride_size=16, in_chans=3, num_classes=1000, embed_dim=768,
                 depth=12, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0.,
                 attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm, act_layer=nn.GELU,
                 num_modalities=0):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, stride_size=stride_size, in_chans=in_chans,
            embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,
                act_layer=act_layer)
            for i in range(depth)])

        # CLIP normalizes the embedded tokens once more before the first block.
        self.ln_pre = norm_layer(embed_dim)
        # CLIP's visual projection W (768 -> 512) into the joint image-text space.
        # Not used for retrieval; TGVA uses it to compare image and text features.
        self.clip_proj = nn.Parameter(torch.zeros(embed_dim, 512))

        # MPRC residuals Delta.
        self.num_modalities = num_modalities
        if num_modalities > 0:
            self.pos_delta = nn.Parameter(
                torch.zeros(num_modalities, depth, 1, num_patches + 1, embed_dim))
        else:
            self.pos_delta = None

        self.norm = norm_layer(embed_dim)

        # Classification head inherited from TransReID. It is never used; it is
        # kept so that the random initialization matches the reported runs.
        self.fc = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.pos_embed, std=.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def residual_increments(self):
        """Adjacent differences B_m^l = Delta_m^l - Delta_m^{l-1} (Delta_m^0 = 0), shape [M, L, 1, N+1, D]."""
        d = self.pos_delta
        zero = d.new_zeros(*d.shape[:1], 1, *d.shape[2:])
        prev = torch.cat([zero, d.narrow(1, 0, d.shape[1] - 1)], dim=1)
        return d - prev

    def forward(self, x, modal_label=None, use_residuals=True, checkpoint_blocks=False):
        """x: [B, 3, H, W]. modal_label: [B] modality index of each image, needed
        by MPRC. use_residuals=False gives the residual-disabled pass of TGVA.
        checkpoint_blocks=True recomputes transformer blocks during backward.
        Returns the class-token feature after the final LayerNorm, [B, D]."""
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        x = self.ln_pre(x)

        increments = None
        if self.pos_delta is not None and use_residuals:
            if modal_label is None:
                raise ValueError('MPRC needs the modality label of every image')
            increments = self.residual_increments()
            modal_label = modal_label.reshape(-1).long()

        for i, blk in enumerate(self.blocks):
            if increments is not None:
                # Select the residual of each image's modality: [B, N+1, D].
                x = x + increments[:, i, 0].index_select(0, modal_label)
            # TGVA keeps two ViT graphs. Checkpoint only the first,
            # residual-enabled pass: this removes the graph that would remain
            # resident during the second pass without paying the recomputation
            # cost for both branches.
            if self.training and checkpoint_blocks:
                x = checkpoint(blk, x)
            else:
                x = blk(x)

        x = self.norm(x)
        return x[:, 0]

    def load_clip_visual(self, param_dict):
        """Load the image encoder of an OpenAI CLIP state dict (`visual.*` keys)."""
        pairs = [('visual.conv1.weight', 'patch_embed.proj.weight'),
                 ('visual.ln_pre.weight', 'ln_pre.weight'),
                 ('visual.ln_pre.bias', 'ln_pre.bias'),
                 ('visual.ln_post.weight', 'norm.weight'),
                 ('visual.ln_post.bias', 'norm.bias'),
                 ('visual.proj', 'clip_proj')]
        for n in range(len(self.blocks)):
            src, dst = 'visual.transformer.resblocks.{}.'.format(n), 'blocks.{}.'.format(n)
            pairs += [(src + 'ln_1.weight', dst + 'norm1.weight'),
                      (src + 'ln_1.bias', dst + 'norm1.bias'),
                      (src + 'attn.in_proj_weight', dst + 'attn.qkv.weight'),
                      (src + 'attn.in_proj_bias', dst + 'attn.qkv.bias'),
                      (src + 'attn.out_proj.weight', dst + 'attn.proj.weight'),
                      (src + 'attn.out_proj.bias', dst + 'attn.proj.bias'),
                      (src + 'ln_2.weight', dst + 'norm2.weight'),
                      (src + 'ln_2.bias', dst + 'norm2.bias'),
                      (src + 'mlp.c_fc.weight', dst + 'mlp.fc1.weight'),
                      (src + 'mlp.c_fc.bias', dst + 'mlp.fc1.bias'),
                      (src + 'mlp.c_proj.weight', dst + 'mlp.fc2.weight'),
                      (src + 'mlp.c_proj.bias', dst + 'mlp.fc2.bias')]

        own = self.state_dict()
        count = 0
        for src, dst in pairs:
            if src not in param_dict:
                raise RuntimeError('CLIP checkpoint is missing {}'.format(src))
            v = param_dict[src]
            if own[dst].shape != v.shape:
                raise RuntimeError('shape mismatch {} {} -> {} {}'.format(
                    src, tuple(v.shape), dst, tuple(own[dst].shape)))
            own[dst].copy_(v)
            count += 1

        own['cls_token'].copy_(param_dict['visual.class_embedding'].reshape(1, 1, -1))
        # CLIP's patch convolution has no bias.
        own['patch_embed.proj.bias'].zero_()
        count += 2

        # 14x14 grid of the 224x224 CLIP input -> 16x8 grid of 256x128 person images
        pe = param_dict['visual.positional_embedding'].unsqueeze(0)
        if pe.shape != self.pos_embed.shape:
            pe = resize_pos_embed(pe, self.pos_embed, self.patch_embed.num_y, self.patch_embed.num_x)
        own['pos_embed'].copy_(pe)
        count += 1

        filled = {dst for _, dst in pairs}
        filled.update(('cls_token', 'pos_embed', 'patch_embed.proj.bias'))
        skipped = sorted(k for k in own if k not in filled)
        print('Loaded %d CLIP visual tensors; %d model tensors left at init: %s'
              % (count, len(skipped), skipped))
        return count


def resize_pos_embed(posemb, posemb_new, hight, width, hw_ratio=1):
    # Rescale the grid of position embeddings when loading from state_dict. Adapted from
    # https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224
    ntok_new = posemb_new.shape[1]

    posemb_token, posemb_grid = posemb[:, :1], posemb[0, 1:]
    ntok_new -= 1

    gs_old_h = int(math.sqrt(len(posemb_grid) * hw_ratio))
    gs_old_w = gs_old_h // hw_ratio
    print('Resized position embedding from size:{} to size: {} with height:{} width: {}'.format(
        posemb.shape, posemb_new.shape, hight, width))
    posemb_grid = posemb_grid.reshape(1, gs_old_h, gs_old_w, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=(hight, width), mode='bilinear')
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, hight * width, -1)
    posemb = torch.cat([posemb_token, posemb_grid], dim=1)
    return posemb


def vit_base_clip(img_size=(256, 128), stride_size=16, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.1,
                  num_modalities=0):
    """CLIP ViT-B/16 image encoder: QuickGELU, ln_pre and LayerNorm eps 1e-5."""
    model = VisionTransformer(
        img_size=img_size, patch_size=16, stride_size=stride_size, embed_dim=768, depth=12, num_heads=12,
        mlp_ratio=4, qkv_bias=True, drop_path_rate=drop_path_rate, drop_rate=drop_rate,
        attn_drop_rate=attn_drop_rate, norm_layer=partial(nn.LayerNorm, eps=1e-5), act_layer=QuickGELU,
        num_modalities=num_modalities)
    return model


def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        print("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
              "The distribution of values may be incorrect.",)

    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    r"""Fills the input Tensor with values drawn from a truncated
    normal distribution. The values are effectively drawn from the
    normal distribution :math:`\mathcal{N}(\text{mean}, \text{std}^2)`
    with values outside :math:`[a, b]` redrawn until they are within
    the bounds.
    """
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)
