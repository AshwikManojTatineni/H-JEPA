"""Evaluate a trained model: planning success (§4.1), cost-space ablation (§4.2, Table 1) and
per-level probes (§3, Fig. 4). Results go next to the checkpoint as JSON.

  python scripts/evaluate.py --run logs/runs/x --plan --probe --ablate
  python scripts/evaluate.py --run logs/runs/x --plan --tasks 5 --set plan.iters=10   # quick check
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hjepa import config as C  # noqa: E402
from hjepa.data import Source  # noqa: E402
from hjepa.hierarchy import HJEPA  # noqa: E402
from hjepa.planner import Planner  # noqa: E402
from hjepa.probe import run_probes  # noqa: E402

TASK_SEEDS = {"sweep": 0, "final": 1}  # separate task sets for compute sweeps and final evaluation


def load_run(run, dev, overrides=()):
    ck = os.path.join(run, "final.pt")
    if not os.path.exists(ck):
        ck = os.path.join(run, "last.pt")
    st = torch.load(ck, map_location=dev, weights_only=False)
    cfg = st["cfg"]
    for o in overrides:
        key, val = o.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for p in path:
            node = node.setdefault(p, {})
        import yaml
        node[last] = yaml.safe_load(val)
    model = HJEPA(cfg).to(dev)
    model.load_state_dict(st["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg


def make_env_and_tasks(cfg, data_dir, n, which, dev):
    src = Source(os.path.join(data_dir, cfg["data"]["val"]))
    seed = TASK_SEEDS[which]
    if cfg["env"] == "fourroom":
        from hjepa.envs import fourroom as fr
        return fr.FourRoomEnv(cfg["img"], seed=seed, device=dev), fr.make_tasks(src, n, seed=seed)
    from hjepa.envs.ogbench_envs import OGBenchEnv, make_tasks
    return OGBenchEnv(cfg["env"]), make_tasks(cfg["env"], src, n, seed=seed)


def plan_eval(model, cfg, args, dev, flat_cost_level=None, tag="plan"):
    pc = C.plan_cfg(cfg)
    if flat_cost_level is not None:
        # Table 1: same level-1 dynamics and flat (LeWM) planner settings; only the cost space changes.
        flat = cfg["plan"]["depth"]["flat"]
        for k in ("lr", "horizon", "samples"):
            pc[k] = [flat[k][0]] + list(pc[k][1:])
    env, tasks = make_env_and_tasks(cfg, args.data_dir, args.tasks or pc["tasks"], args.task_set, dev)
    planner = Planner(model, pc, dev)
    eps = []
    for i, task in enumerate(tasks):
        r = planner.run_episode(env, task, pc["budget"], seed=cfg["seed"] * 1000 + i,
                                count_flops=args.flops, flat_cost_level=flat_cost_level)
        eps.append(r)
        print(f"[{tag}] task {i:3d}: success={r['success']} steps={r['steps']} replans={r['replans']} "
              f"{r['seconds']:.1f}s" + (f" {r['tflops']:.2f} TFLOPs" if args.flops else ""), flush=True)
    sr = float(np.mean([e["success"] for e in eps]))
    out = {"success_rate": sr, "n_tasks": len(eps), "task_set": args.task_set, "planner": pc,
           "mean_tflops": float(np.mean([e["tflops"] for e in eps])) if args.flops else None,
           "mean_seconds": float(np.mean([e["seconds"] for e in eps])), "episodes": eps}
    print(f"[{tag}] success {100 * sr:.1f}% over {len(eps)} tasks", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data_dir", default=os.environ.get("HJEPA_DATA", "data"))
    p.add_argument("--plan", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--ablate", action="store_true", help="flat planning with each level's goal cost (Table 1)")
    p.add_argument("--flops", action="store_true", help="count planner FLOPs (slower)")
    p.add_argument("--tasks", type=int, default=None)
    p.add_argument("--task_set", default="final", choices=list(TASK_SEEDS))
    p.add_argument("--set", nargs="*", default=[])
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_run(args.run, dev, args.set)
    t0 = time.time()

    def dump(name, obj):
        with open(os.path.join(args.run, name), "w") as f:
            json.dump(obj, f, indent=2)
        print("wrote", os.path.join(args.run, name))

    if args.probe:
        src = Source(os.path.join(args.data_dir, cfg["data"]["probe"]))
        d = cfg["data"]
        nmse = run_probes(model, src, dev, cfg["img"], d["probe_train"], d["probe_eval"], d.get("probe_epochs", 25),
                          seed=cfg["seed"])
        print("probe NMSE per level:", json.dumps(nmse))
        dump("probe.json", {"nmse": nmse, "levels": model.levels})
    if args.plan:
        dump(f"plan_{args.task_set}.json", plan_eval(model, cfg, args, dev))
    if args.ablate and model.levels > 1:
        res = {}
        for k in range(model.levels):
            res[f"L{k + 1}"] = plan_eval(model, cfg, args, dev, flat_cost_level=k, tag=f"cost L{k + 1}")
            res[f"L{k + 1}"].pop("episodes")
        dump("ablation.json", res)
    print(f"evaluation took {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
