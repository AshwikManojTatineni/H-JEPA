"""H-JEPA: a stack of action-conditioned JEPAs trained end to end (paper §2.1, §C.1).

Clip layout (Table 3): the top level sees T=4 states; with stride s and window w=1 each level
below needs n_{l-1} = (n_l - 1) s + 1 states, so level 1 needs 4, 7, 13, 25 frames for 1-4 levels.
Every level trains on a random 4-state crop of its own stream with a causal predictor over c=3
context states (three teacher-forced one-step targets). Gradients from upper levels flow into the
lower encoders: there is no stop-gradient, EMA target or pretrained weight.

`upper_encoder: identity` gives the HWM baseline [92]: every level predicts in the level-1 space.
"""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import IDMHead, MacroActionEncoder, MLPEncoder, PixelEncoder, PrimitiveActionEncoder, Predictor
from .sigreg import SIGReg


def frames_per_level(levels, stride=2, top_states=4):
    """n_l for l = 1..L (index 0 is level 1)."""
    n = [top_states]
    for _ in range(levels - 1):
        n.insert(0, (n[0] - 1) * stride + 1)
    return n


def min_clip_env_steps(levels, frameskip=5, stride=2, top_states=4):
    return (frames_per_level(levels, stride, top_states)[0] - 1) * frameskip + 1


class Identity(nn.Module):
    def forward(self, z):
        return z


class HJEPA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        L = self.levels = cfg["levels"]
        self.stride = cfg.get("stride", 2)
        assert cfg.get("window", 1) == 1, "only window w=1 (pointwise upper encoders) is implemented"
        self.ctx = cfg.get("context", 3)
        self.top_states = cfg.get("top_states", 4)
        self.n = frames_per_level(L, self.stride, self.top_states)
        d = cfg["latent_dim"]
        prim = cfg["action_dim"] * cfg["frameskip"]
        self.prim_dim = prim
        p = cfg["predictor"]
        u = cfg["upper"]
        identity = u.get("encoder", "mlp") == "identity"

        self.enc = nn.ModuleList([PixelEncoder(cfg)])
        self.act = nn.ModuleList([PrimitiveActionEncoder(prim, cfg["act_emb_dim"])])
        self.pred = nn.ModuleList([Predictor(d, cfg["act_emb_dim"], p["width"], p["depth"], p["heads"], p["ff"],
                                             dropout=p.get("dropout", 0.0))])
        self.dims = [d]
        self.act_dims = [prim]  # what the planner optimises at each level
        for l in range(1, L):
            dl = d if identity else u.get("latent_dim", d)
            self.enc.append(Identity() if identity else MLPEncoder(self.dims[-1], dl, u["enc_hidden"]))
            in_a = cfg["act_emb_dim"] if l == 1 else u["macro_dim"]
            self.act.append(MacroActionEncoder(in_a, u["macro_dim"], self.stride, bank=u.get("bank", 4000)))
            up = u["predictor"]
            self.pred.append(Predictor(dl, u["macro_dim"], up["width"], up["depth"], up["heads"], up["ff"],
                                       dropout=up.get("dropout", 0.0)))
            self.dims.append(dl)
            self.act_dims.append(u["macro_dim"])

        idm = cfg.get("idm", {}).get("gamma", [0.0] * L)
        self.idm_gamma = (idm + [idm[-1]] * L)[:L] if isinstance(idm, list) else [idm] * L
        self.idm = nn.ModuleList(IDMHead(self.dims[l], self.act_dims[l]) if self.idm_gamma[l] > 0 else nn.Identity()
                                 for l in range(L))
        sg = cfg["sigreg"]
        lam = sg["lam"]
        self.lam = (lam + [lam[-1]] * L)[:L] if isinstance(lam, list) else [lam] * L
        self.sigreg = SIGReg(sg.get("proj", 1024))

        # Primitive-action normalisation statistics (set from the dataset before training).
        self.register_buffer("act_mean", torch.zeros(cfg["action_dim"]))
        self.register_buffer("act_std", torch.ones(cfg["action_dim"]))

    # ------------------------------------------------------------------------------------------
    def level_params(self, l):
        mods = [self.enc[l], self.act[l], self.pred[l], self.idm[l]]
        return [p for m in mods for p in m.parameters()]

    def encode_frames(self, pixels, proprio, idx):
        """Encode only the level-1 frames in `idx`; scatter them into a (B, n1, D) tensor."""
        B, n1 = pixels.shape[:2]
        idx_t = torch.tensor(idx, device=pixels.device)
        zp = self.enc[0](pixels[:, idx_t], None if proprio is None else proprio[:, idx_t])
        z = zp.new_zeros(B, n1, zp.shape[-1])
        return z.index_copy(1, idx_t, zp)

    def level_loss(self, l, z, a, target_a, step, c0=None):
        """z: (B, n_l, D) stream, a: (B, n_l - 1, A) actions. A 4-state crop (random unless c0 is
        given) and causal one-step prediction over c=3 context states, plus SIGReg (and IDM)."""
        T, k = self.top_states, self.ctx
        if c0 is None:
            c0 = random.randint(0, z.shape[1] - T)
        zc, ac = z[:, c0:c0 + T], a[:, c0:c0 + T - 1]
        pred = self.pred[l](zc[:, :k], ac[:, :k])
        out = {"pred": F.mse_loss(pred.float(), zc[:, 1:k + 1].float())}
        out["sigreg"] = self.sigreg(zc.transpose(0, 1), seed=step * 31 + l)  # (T, N, D) grouping
        if self.idm_gamma[l] > 0:
            tgt = target_a[:, c0:c0 + T - 1].detach()  # sg[a_t]: primitive at l=1, macro above
            out["idm"] = F.mse_loss(self.idm[l](zc[:, :-1], zc[:, 1:]).float(), tgt.float())
        out["loss"] = out["pred"] + self.lam[l] * out["sigreg"] + self.idm_gamma[l] * out.get("idm", 0.0)
        return out

    def forward(self, batch, step=0):
        """batch: pixels (B, n1, H, W, 3) uint8, actions (B, n1-1, frameskip*A) normalised,
        optional proprio (B, n1, P). Returns the summed objective and per-level logs."""
        pix, act, prop = batch["pixels"], batch["actions"], batch.get("proprio")
        n1, T, s = self.n[0], self.top_states, self.stride
        assert pix.shape[1] == n1, f"expected {n1} level-1 frames, got {pix.shape[1]}"
        # Encode only the level-1 frames that are used: every s-th one (feeds the upper levels)
        # and the level-1 crop. Unused positions stay zero and are never read.
        c1 = random.randint(0, n1 - T)
        need = sorted(set(range(0, n1, s) if self.levels > 1 else []) | set(range(c1, c1 + T)))
        z = self.encode_frames(pix, prop, need)
        a = self.act[0](act)

        logs, total = {}, 0.0
        for l in range(self.levels):
            if l > 0:
                z = self.enc[l](z[:, ::s])   # z^(l)_t = E^(l)(z^(l-1)_{t s})        (Eq. 1, w=1)
                a = self.act[l](a)           # a^(l)_t = A^(l)(a^(l-1)_{t s:(t+1) s})
            out = self.level_loss(l, z, a, act if l == 0 else a, step, c0=c1 if l == 0 else None)
            total = total + out["loss"]
            logs.update({f"l{l + 1}/{k}": v.detach() for k, v in out.items() if torch.is_tensor(v)})
        logs["loss"] = total.detach()
        return total, logs

    # ------------------------------------------------------------------------------------------
    # Planning helpers
    @torch.no_grad()
    def encode_all(self, pixels, proprio=None):
        """Pointwise encoding of single observations through every level: list of (..., D_l)."""
        zs = [self.enc[0](pixels, proprio)]
        for l in range(1, self.levels):
            zs.append(self.enc[l](zs[-1]))
        return zs

    def lift(self, z, frm, to):
        """Map level-`frm` latents to level `to` (0-based) through E^(frm+1..to)."""
        for l in range(frm + 1, to + 1):
            z = self.enc[l](z)
        return z

    def macro_prior(self, l):
        return self.act[l].prior()
