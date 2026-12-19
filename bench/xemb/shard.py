"""Split a task set into shards and merge the shards' results, so one evaluation can run as several
processes side by side on one GPU (docs/cross_embodiment.md; bench/xemb.slurm jepa).

    python bench/xemb/shard.py split <tasks.pt> <K> <shard_dir>     # writes <shard_dir>/<name>_<i>of<K>.pt
    python bench/xemb/shard.py merge <run_dir> <K>                    # <run_dir>/shards/<i>/metrics.yaml
                                                                      #   -> <run_dir>/metrics.yaml

Shard i holds tasks i, i+K, i+2K, ... (interleaved, so slow and fast tasks spread evenly). The merged
metrics.yaml lists episode_successes in the original task order, the format bench/summary.py and
bench/xemb/summary.py read, plus the success rate and the shard count.
"""
import os
import re
import sys


def split(src, k, out_dir):
    import torch
    payload = torch.load(src, map_location="cpu", weights_only=False)
    name = os.path.splitext(os.path.basename(src))[0]
    os.makedirs(out_dir, exist_ok=True)
    n = len(payload["data"])
    for i in range(k):
        idx = list(range(i, n, k))
        path = os.path.join(out_dir, f"{name}_{i}of{k}.pt")
        if os.path.exists(path):
            continue
        shard = dict(payload)
        shard["data"] = [payload["data"][j] for j in idx]
        for key in ("episodes_idx", "start_steps"):
            if key in payload and payload[key] is not None and len(payload[key]) == n:
                shard[key] = [payload[key][j] for j in idx]
        shard["shard"] = {"index": i, "of": k, "tasks": idx}
        torch.save(shard, path + ".tmp")
        os.replace(path + ".tmp", path)
    print(f"{name}: {n} tasks in {k} shards -> {out_dir}")


def successes(path):
    text = open(path).read()
    block = re.search(r"^episode_successes:\n((?:- .*\n?)+)", text, re.M)
    if not block:
        raise SystemExit(f"{path}: no episode_successes")
    return [line[2:].strip().lower() == "true" for line in block.group(1).splitlines()]


def merge(run_dir, k):
    parts = [os.path.join(run_dir, "shards", str(i), "metrics.yaml") for i in range(k)]
    missing = [p for p in parts if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{run_dir}: {len(missing)} of {k} shards unfinished")
    per = [successes(p) for p in parts]
    n = sum(map(len, per))
    merged = [None] * n
    for i, s in enumerate(per):
        for j, v in enumerate(s):
            merged[i + j * k] = v
    with open(os.path.join(run_dir, "metrics.yaml.tmp"), "w") as f:
        f.write("episode_successes:\n" + "".join(f"- {str(v).lower()}\n" for v in merged))
        f.write(f"success_rate: {100 * sum(merged) / n:.4f}\nmerged_from_shards: {k}\n")
    os.replace(os.path.join(run_dir, "metrics.yaml.tmp"), os.path.join(run_dir, "metrics.yaml"))
    print(f"{run_dir}: {sum(merged)}/{n} successes from {k} shards")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "split":
        split(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif cmd == "merge":
        merge(sys.argv[2], int(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
