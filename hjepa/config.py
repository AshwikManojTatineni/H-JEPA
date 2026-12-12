import copy
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model variants compared in the paper: LeWM (flat), H-JEPA, and HWM (identity upper encoders).
VARIANTS = {"lewm": ("mlp", 1), "hjepa": ("mlp", None), "hwm": ("identity", None)}


def load(env, model="hjepa", levels=None, overrides=()):
    with open(os.path.join(ROOT, "configs", f"{env}.yaml")) as f:
        cfg = yaml.safe_load(f)
    enc, fixed = VARIANTS[model]
    cfg["model"] = model
    cfg["levels"] = fixed or levels or cfg.get("levels", 2)
    cfg["upper"]["encoder"] = enc
    if model == "lewm":
        cfg["sigreg"]["lam"] = cfg["sigreg"].get("lam_lewm", cfg["sigreg"]["lam"])
    for o in overrides:
        key, val = o.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for p in path:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(val)
    return cfg


def plan_cfg(cfg):
    """Planner settings for this model's depth (Table 7)."""
    p = copy.deepcopy(cfg["plan"])
    key = "flat" if cfg["levels"] == 1 else f"l{cfg['levels']}"
    p.update(p.pop("depth", {}).get(key, {}))
    return p
