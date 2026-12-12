"""Episodic datasets and the H-JEPA clip sampler (paper §C.1, Table 3).

A *source* is a directory of flat .npy arrays, episodes back to back (the OGBench layout):
  actions (N, A) float32, terminals (N,) float32 (1 on the last step of an episode),
  observations (N, H, W, 3) uint8   -- image sources (OGBench), or
  states (N, S) + doors (N, 4)      -- FourRoom, rendered on the GPU,
  proprio (N, P) optional, probe_<entity> (N, k) optional ground-truth entities for probing.
The action at the last step of an episode has no successor and is never used.

A training sample is one clip: n_1 level-1 frames taken every `frameskip` env steps, plus the
n_1 - 1 action blocks between them (the `frameskip` primitive actions concatenated). An episode
of length T yields T - frameskip * n_1 + 1 clips (the loader reserves frameskip * n_1 steps).
"""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset


def save_source(path, arrays, meta=None):
    os.makedirs(path, exist_ok=True)
    for k, v in arrays.items():
        np.save(os.path.join(path, f"{k}.npy"), v)
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta or {}, f, indent=2)


class Source:
    def __init__(self, path):
        self.path = path
        self.a = {}
        for f in os.listdir(path):
            if f.endswith(".npy"):
                self.a[f[:-4]] = np.load(os.path.join(path, f), mmap_mode="r")
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        term = np.asarray(self.a["terminals"])
        ends = np.where(term > 0)[0]
        self.ep_start = np.concatenate([[0], ends[:-1] + 1])
        self.ep_len = ends - self.ep_start + 1

    def __getitem__(self, k):
        return self.a[k]

    def __contains__(self, k):
        return k in self.a


class ClipDataset(Dataset):
    def __init__(self, paths, n_frames, frameskip=5, max_transitions=None, act_mean=None, act_std=None):
        self.sources = [Source(p) for p in paths]
        self.n, self.fs = n_frames, frameskip
        reserve = frameskip * n_frames
        index, budget = [], max_transitions
        for si, s in enumerate(self.sources):
            for e0, ln in zip(s.ep_start, s.ep_len):
                if budget is not None:
                    if budget <= 0:
                        break
                    budget -= ln
                k = ln - reserve + 1
                if k > 0:
                    index.append((si, e0, k))
        self.index = np.array(index, dtype=np.int64).reshape(-1, 3)
        self.cum = np.cumsum(self.index[:, 2])
        if act_mean is None:
            acts = np.concatenate([np.asarray(s["actions"][:: max(1, len(s["actions"]) // 200000)])
                                   for s in self.sources])
            act_mean, act_std = acts.mean(0), acts.std(0) + 1e-6
        self.act_mean = np.asarray(act_mean, np.float32)
        self.act_std = np.asarray(act_std, np.float32)
        self.kind = "states" if "states" in self.sources[0] else "observations"

    def __len__(self):
        return int(self.cum[-1]) if len(self.cum) else 0

    def __getitem__(self, i):
        j = int(np.searchsorted(self.cum, i, side="right"))
        off = i - (self.cum[j - 1] if j else 0)
        si, e0, _ = self.index[j]
        s = self.sources[si]
        start = e0 + off
        fr = start + self.fs * np.arange(self.n)
        steps = start + np.arange(self.fs * (self.n - 1))
        act = (np.asarray(s["actions"][steps]) - self.act_mean) / self.act_std
        out = {"actions": torch.from_numpy(act.reshape(self.n - 1, -1).astype(np.float32))}
        if self.kind == "states":
            out["states"] = torch.from_numpy(np.asarray(s["states"][fr], np.float32))
            out["doors"] = torch.from_numpy(np.asarray(s["doors"][fr]))
        else:
            out["pixels"] = torch.from_numpy(np.asarray(s["observations"][fr]))
        if "proprio" in s:
            out["proprio"] = torch.from_numpy(np.asarray(s["proprio"][fr], np.float32))
        return out


def to_device(batch, device, img):
    """Move a collated batch to the device, rendering FourRoom states into frames there."""
    out = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    if "states" in out:
        from .envs.fourroom import render
        out["pixels"] = render(out.pop("states"), out.pop("doors"), img)
    return out


def frames_for_probe(src, idx, device, img):
    """Pixels (and proprio) for flat indices of a source, for probing and planning tasks."""
    out = {}
    if "states" in src:
        from .envs.fourroom import render
        st = torch.as_tensor(np.asarray(src["states"][idx], np.float32), device=device)
        dr = torch.as_tensor(np.asarray(src["doors"][idx]), device=device)
        out["pixels"] = render(st, dr, img)
    else:
        out["pixels"] = torch.as_tensor(np.asarray(src["observations"][idx]), device=device)
    if "proprio" in src:
        out["proprio"] = torch.as_tensor(np.asarray(src["proprio"][idx], np.float32), device=device)
    return out
