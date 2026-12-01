"""Frozen CLIP text encoder and the learnable view--modality prompts of TGVA.

For each modality m and view v the prompt token sequence is

    [SOT] a photo of a [a_v] view [b_m] person with [c_1] ... [c_K] . [EOT]

where a_v (view), b_m (modality) and the shared context vectors c_1..c_K are
learnable. The frozen text encoder maps each sequence to a text anchor t_{m,v}.
a_v and b_m are initialized from the embeddings of the words 'aerial'/'ground'
and 'rgb'/'infrared'/'thermal'; c_k ~ N(0, 0.02^2).
"""

import os

import torch
import torch.nn as nn

PLACEHOLDER = 'X'
SOT, EOT = 49406, 49407
CONTEXT_LENGTH = 77


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    """One block of the CLIP text transformer (parameter names follow CLIP)."""

    def __init__(self, width, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads)
        self.ln_1 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 4), QuickGELU(), nn.Linear(width * 4, width))
        self.ln_2 = nn.LayerNorm(width)

    def forward(self, x, attn_mask):
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False, attn_mask=attn_mask)[0]
        return x + self.mlp(self.ln_2(x))


class CLIPTextEncoder(nn.Module):
    """OpenAI CLIP text transformer (causal attention mask, feature read at the
    end-of-text token). All parameters are frozen."""

    def __init__(self, width=512, layers=12, heads=8, vocab=49408,
                 context_length=CONTEXT_LENGTH, embed_dim=512):
        super().__init__()
        self.width, self.context_length = width, context_length
        self.token_embedding = nn.Embedding(vocab, width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length, width))
        self.resblocks = nn.ModuleList([ResidualAttentionBlock(width, heads)
                                        for _ in range(layers)])
        self.ln_final = nn.LayerNorm(width)
        self.text_projection = nn.Parameter(torch.empty(width, embed_dim))
        mask = torch.full((context_length, context_length), float('-inf'))
        self.register_buffer('attn_mask', torch.triu(mask, diagonal=1), persistent=False)
        self._init_like_clip(width, layers)
        self.freeze()

    def freeze(self):
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def _init_like_clip(self, width, layers):
        """Initialization of the text half of CLIP (overwritten by load_clip)."""
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        proj_std = (width ** -0.5) * ((2 * layers) ** -0.5)
        attn_std, fc_std = width ** -0.5, (2 * width) ** -0.5
        for blk in self.resblocks:
            nn.init.normal_(blk.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(blk.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(blk.mlp[0].weight, std=fc_std)
            nn.init.normal_(blk.mlp[2].weight, std=proj_std)
        nn.init.normal_(self.text_projection, std=width ** -0.5)

    def forward(self, embeddings, eot_index):
        """embeddings: [N, ctx, width] token embeddings with the learnable slots filled in."""
        x = embeddings + self.positional_embedding.to(embeddings.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        for blk in self.resblocks:
            x = blk(x, self.attn_mask.to(x.dtype))
        x = x.permute(1, 0, 2)
        x = self.ln_final(x)
        x = x[torch.arange(x.shape[0], device=x.device), eot_index]
        return x @ self.text_projection

    def load_clip(self, param_dict):
        """Load the text half of an OpenAI CLIP state dict."""
        pairs = [('token_embedding.weight', 'token_embedding.weight'),
                 ('positional_embedding', 'positional_embedding'),
                 ('ln_final.weight', 'ln_final.weight'),
                 ('ln_final.bias', 'ln_final.bias'),
                 ('text_projection', 'text_projection')]
        for n in range(len(self.resblocks)):
            src, dst = 'transformer.resblocks.{}.'.format(n), 'resblocks.{}.'.format(n)
            for suffix in ('attn.in_proj_weight', 'attn.in_proj_bias',
                           'attn.out_proj.weight', 'attn.out_proj.bias',
                           'ln_1.weight', 'ln_1.bias', 'ln_2.weight', 'ln_2.bias'):
                pairs.append((src + suffix, dst + suffix))
            pairs.append((src + 'mlp.c_fc.weight', dst + 'mlp.0.weight'))
            pairs.append((src + 'mlp.c_fc.bias', dst + 'mlp.0.bias'))
            pairs.append((src + 'mlp.c_proj.weight', dst + 'mlp.2.weight'))
            pairs.append((src + 'mlp.c_proj.bias', dst + 'mlp.2.bias'))

        own, count = self.state_dict(), 0
        for src, dst in pairs:
            if src not in param_dict:
                raise RuntimeError('CLIP checkpoint is missing {}'.format(src))
            v = param_dict[src]
            if own[dst].shape != v.shape:
                raise RuntimeError('shape mismatch {} {} -> {} {}'.format(
                    src, tuple(v.shape), dst, tuple(own[dst].shape)))
            own[dst].copy_(v)
            count += 1
        self.freeze()
        print('CLIP text encoder: loaded %d / %d tensors, frozen' % (count, len(pairs)))
        return count


class ViewPrompts(nn.Module):
    """The |M| x |V| prompts of TGVA and their text anchors.

    forward() returns the anchors [|M| * |V|, 512] in modality-major order:
    row m * |V| + v is t_{m,v} (for the default words: aerial RGB, ground RGB,
    aerial NIR, ground NIR, aerial TIR, ground TIR).
    """

    def __init__(self, text_encoder, template, n_ctx, view_words, modality_words, tokenizer=None):
        super().__init__()
        self.text = text_encoder
        self.n_ctx = n_ctx
        self.view_words = tuple(view_words)
        self.modality_words = tuple(modality_words)
        self.n_view = len(self.view_words)
        self.n_modality = len(self.modality_words)
        self.n_anchor = self.n_view * self.n_modality

        tok = tokenizer if tokenizer is not None else build_tokenizer()
        ph = tok.encode(PLACEHOLDER)
        if len(ph) != 1:
            raise RuntimeError('the placeholder {!r} must be a single token'.format(PLACEHOLDER))
        ph = ph[0]

        ids = [SOT] + tok.encode(template) + [EOT]
        slots = [i for i, t in enumerate(ids) if t == ph]
        if len(slots) != 2 + n_ctx:
            raise RuntimeError(
                'the template has {} placeholders; expected 1 view + 1 modality + {} context slots'
                .format(len(slots), n_ctx))
        self.view_slot = slots[0]
        self.modality_slot = slots[1]
        self.ctx_slots = slots[2:]
        self.eot_index = len(ids) - 1

        padded = ids + [0] * (text_encoder.context_length - len(ids))
        self.register_buffer('token_ids', torch.tensor(padded).long(), persistent=False)

        width = text_encoder.width

        def from_words(words):
            with torch.no_grad():
                table = text_encoder.token_embedding.weight
                out = []
                for w in words:
                    t = tok.encode(w)
                    if len(t) != 1:
                        raise RuntimeError('{!r} is not a single CLIP token'.format(w))
                    out.append(table[t[0]].clone())
                return torch.stack(out)

        self.view_ctx = nn.Parameter(from_words(self.view_words))              # a_v, [|V|, width]
        self.modality_ctx = nn.Parameter(from_words(self.modality_words))      # b_m, [|M|, width]
        self.shared_ctx = nn.Parameter(torch.empty(n_ctx, width).normal_(std=0.02))  # c_k, [K, width]

        print('Text prompts: %d anchors (%d views x %d modalities), learnable slots at %s, EOT at %d'
              % (self.n_anchor, self.n_view, self.n_modality,
                 [self.view_slot, self.modality_slot] + self.ctx_slots, self.eot_index))

    def forward(self):
        n = self.n_anchor
        ids = self.token_ids.unsqueeze(0).expand(n, -1)
        emb = self.text.token_embedding(ids).clone()  # [n, ctx, width]
        view_of = torch.arange(n, device=emb.device) % self.n_view
        mod_of = torch.arange(n, device=emb.device) // self.n_view
        emb[:, self.view_slot] = self.view_ctx[view_of]
        emb[:, self.modality_slot] = self.modality_ctx[mod_of]
        emb[:, self.ctx_slots] = self.shared_ctx.unsqueeze(0).expand(n, -1, -1)
        eot = torch.full((n,), self.eot_index, dtype=torch.long, device=emb.device)
        return self.text(emb, eot)


def build_tokenizer():
    from .clip_tokenizer import SimpleTokenizer
    vocab = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bpe_simple_vocab_16e6.txt.gz')
    return SimpleTokenizer(vocab)
