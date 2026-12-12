"""Building blocks of one H-JEPA level (paper §2.1, §C.1).

Level 1 (LeWM): ViT encoder whose [CLS] token goes through an MLP projector with BatchNorm,
optionally concatenated with a proprioception embedding; an action encoder for the primitive
action block; a causal transformer predictor conditioned on actions through adaptive LayerNorm.
Upper levels: a two-layer MLP state encoder on the lower latent, a one-layer transformer that
pools s lower-level action embeddings into a small macro-action, and the same kind of predictor.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def projector(d_in, d_out, hidden=2048):
    """One-hidden-layer MLP with BatchNorm (the LeWM projector)."""
    return nn.Sequential(nn.Linear(d_in, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Linear(hidden, d_out))


def apply_flat(module, x):
    """Apply a module that expects (N, D) to (..., D)."""
    shape = x.shape
    return module(x.reshape(-1, shape[-1])).reshape(*shape[:-1], -1)


# ----------------------------------------------------------------------------------------------
# ViT encoder
# ----------------------------------------------------------------------------------------------
class Attention(nn.Module):
    """Multi-head self-attention with a fixed head width (inner width = heads x dim_head), so any
    model width works with any head count (e.g. width 224 with 12 heads, Table 4)."""

    def __init__(self, dim, heads, dim_head=64, dropout=0.0):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(dim, 3 * heads * dim_head)
        self.out = nn.Linear(heads * dim_head, dim)

    def forward(self, x, causal=False):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(o.transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, dim, heads, ff, dropout=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dropout=dropout)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, dim))

    def forward(self, x, causal=False):
        x = x + self.attn(self.n1(x), causal)
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    """ViT-Tiny by default (width 192, depth 12, 3 heads); returns the [CLS] token."""

    def __init__(self, img=224, patch=14, dim=192, depth=12, heads=3, ff=768, channels=3):
        super().__init__()
        self.patch = nn.Conv2d(channels, dim, patch, patch)
        n = (img // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, ff) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.dim = dim

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.norm(x[:, 0])


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PixelEncoder(nn.Module):
    """E^(1): uint8 frames (..., H, W, 3) [+ proprio] -> latent (..., d)."""

    def __init__(self, cfg):
        super().__init__()
        e = cfg["encoder"]
        self.vit = ViT(cfg["img"], e["patch"], e["width"], e["depth"], e["heads"], e["ff"])
        d = cfg["latent_dim"]
        self.proprio_dim = cfg.get("proprio_dim", 0)
        pix_dim = d - (e["proprio_emb"] if self.proprio_dim else 0)
        self.proj = projector(e["width"], pix_dim, e["proj_hidden"])
        if self.proprio_dim:
            self.prop = nn.Sequential(nn.Linear(self.proprio_dim, 256), nn.GELU(), nn.Linear(256, e["proprio_emb"]))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, pixels, proprio=None):
        lead = pixels.shape[:-3]
        x = pixels.reshape(-1, *pixels.shape[-3:]).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        z = self.proj(self.vit(x))
        if self.proprio_dim:
            z = torch.cat([z, self.prop(proprio.reshape(-1, self.proprio_dim).float())], -1)
        return z.reshape(*lead, -1)


# ----------------------------------------------------------------------------------------------
# Predictor: causal transformer with adaptive-LayerNorm action conditioning
# ----------------------------------------------------------------------------------------------
class AdaBlock(nn.Module):
    """DiT-style block: LayerNorm shift/scale and residual gates come from the action embedding
    of the same timestep (zero-initialised, so the block starts as identity)."""

    def __init__(self, dim, heads, ff, cond_dim, dropout=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = Attention(dim, heads, dropout=dropout)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c):
        s1, b1, g1, s2, b2, g2 = self.ada(c).chunk(6, -1)
        h = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(h, causal=True)
        h = self.n2(x) * (1 + s2) + b2
        return x + g2 * self.mlp(h)


class Predictor(nn.Module):
    """F^(l): (z_{1:c}, a_{1:c}) -> predictions of z_{2:c+1} (teacher-forced, causal)."""

    def __init__(self, latent_dim, act_dim, width, depth, heads, ff, max_len=16, dropout=0.0, proj_hidden=2048):
        super().__init__()
        self.inp = nn.Linear(latent_dim, width)
        self.act = nn.Sequential(nn.Linear(act_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.pos = nn.Parameter(torch.randn(1, max_len, width) * 0.02)
        self.blocks = nn.ModuleList(AdaBlock(width, heads, ff, width, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.proj = projector(width, latent_dim, proj_hidden)

    def forward(self, z, a):
        T = z.shape[1]
        x = self.inp(z) + self.pos[:, :T]
        c = self.act(a)
        for b in self.blocks:
            x = b(x, c)
        return apply_flat(self.proj, self.norm(x))

    def step(self, z, a):
        """One planning step with context c=1: z (S, D), a (S, A) -> (S, D)."""
        return self.forward(z.unsqueeze(1), a.unsqueeze(1))[:, 0]


# ----------------------------------------------------------------------------------------------
# Action encoders
# ----------------------------------------------------------------------------------------------
class PrimitiveActionEncoder(nn.Module):
    """A^(1): concatenated primitive actions of one level-1 step -> embedding."""

    def __init__(self, in_dim, out_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, a):
        return self.net(a)


class MacroActionEncoder(nn.Module):
    """A^(l), l>1: a one-layer transformer pools s lower-level action embeddings into a
    macro-action. Keeps the last `bank` training macro-actions for the planner's action prior (§E)."""

    def __init__(self, in_dim, out_dim, stride, width=64, heads=4, bank=4000):
        super().__init__()
        self.stride = stride
        self.inp = nn.Linear(in_dim, width)
        self.pos = nn.Parameter(torch.randn(1, stride, width) * 0.02)
        self.layer = Block(width, heads, 4 * width)
        self.out = nn.Linear(width, out_dim)
        self.register_buffer("bank", torch.zeros(bank, out_dim))
        self.register_buffer("bank_n", torch.zeros((), dtype=torch.long))

    def forward(self, a):
        """a: (B, T*s, in_dim) lower-level action embeddings -> (B, T, out_dim)."""
        B, Ts, _ = a.shape
        T = Ts // self.stride
        x = self.inp(a[:, : T * self.stride]).reshape(B * T, self.stride, -1) + self.pos
        m = self.out(self.layer(x).mean(1)).reshape(B, T, -1)
        if self.training:
            self._remember(m.detach().reshape(-1, m.shape[-1]))
        return m

    @torch.no_grad()
    def _remember(self, m):
        k = len(self.bank)
        m = m[-k:].float()
        idx = (self.bank_n + torch.arange(len(m), device=m.device)) % k
        self.bank[idx] = m
        self.bank_n += len(m)

    def prior(self):
        """Samples seen in training (for the Gaussian init and percentile clipping)."""
        n = int(min(self.bank_n.item(), len(self.bank)))
        if n == 0:
            raise RuntimeError("macro-action bank is empty; was the model trained?")
        return self.bank[:n]


class MLPEncoder(nn.Module):
    """E^(l), l>1, window w=1: a two-layer MLP applied pointwise to the lower latent."""

    def __init__(self, d_in, d_out, hidden=384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, d_out))

    def forward(self, z):
        return self.net(z)


class IDMHead(nn.Module):
    """I^(l): (z_t, z_{t+1}) -> action relating them (Eq. 8)."""

    def __init__(self, latent_dim, act_dim, hidden=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * latent_dim, hidden), nn.GELU(), nn.Linear(hidden, act_dim))

    def forward(self, z0, z1):
        return self.net(torch.cat([z0, z1], -1))
