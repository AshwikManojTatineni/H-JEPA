"""Post-hoc MLP probes on frozen latents (paper §3, §D).

Every frame of a held-out probing set is encoded through the hierarchy without striding (w=1
encoders are pointwise), giving one detached latent per level. For each entity and level a
two-layer MLP (hidden 512, LayerNorm, GELU) regresses the z-scored entity; we report the
variance-normalised error (NMSE) on held-out episodes, averaged over the entity's dimensions:
~1 means no better than the mean, ~0 means recovered.
"""
import numpy as np
import torch
import torch.nn as nn

from .data import frames_for_probe


@torch.no_grad()
def encode_source(model, src, idx, device, img, batch=512):
    zs = [[] for _ in range(model.levels)]
    for i in range(0, len(idx), batch):
        o = frames_for_probe(src, idx[i:i + batch], device, img)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model.encode_all(o["pixels"], o.get("proprio"))
        for l, z in enumerate(out):
            zs[l].append(z.float().cpu())
    return [torch.cat(z) for z in zs]


def fit_probe(xtr, ytr, xev, yev, device, epochs=25, lr=1e-3, batch=128):
    mu, sd = ytr.mean(0), ytr.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(xtr.shape[1], 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, ytr.shape[1])).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    xtr, ytrn = xtr.to(device), ((ytr - mu) / sd).to(device)
    n = len(xtr)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch):
            j = perm[i:i + batch]
            loss = ((net(xtr[j]) - ytrn[j]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = torch.cat([net(xev[i:i + 4096].to(device)).cpu() for i in range(0, len(xev), 4096)]) * sd + mu
    var = yev.var(0) + 1e-12
    return float((((pred - yev) ** 2).mean(0) / var).mean())


def run_probes(model, src, device, img, n_train, n_eval, epochs=25, seed=0):
    """Split by episode (later episodes are the evaluation split), subsample frames."""
    rng = np.random.default_rng(seed)
    entities = [k for k in src.a if k.startswith("probe_")]
    n_ep = len(src.ep_start)
    cut = int(n_ep * n_train / (n_train + n_eval))
    def frames(eps, n):
        allf = np.concatenate([np.arange(src.ep_start[e], src.ep_start[e] + src.ep_len[e]) for e in eps])
        return np.sort(rng.choice(allf, min(n, len(allf)), replace=False))
    tr = frames(range(cut), n_train)
    ev = frames(range(cut, n_ep), n_eval)
    ztr = encode_source(model, src, tr, device, img)
    zev = encode_source(model, src, ev, device, img)
    out = {}
    for ent in entities:
        y = np.asarray(src[ent], np.float32)
        ytr, yev = torch.from_numpy(y[tr]), torch.from_numpy(y[ev])
        out[ent[6:]] = [fit_probe(ztr[l], ytr, zev[l], yev, device, epochs) for l in range(model.levels)]
    return out
