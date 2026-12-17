"""Does the frozen planner see a different arm as a different scene? (docs/cross_embodiment.md, section 9.3)

Run from the authors' h_jepa/ folder (their checkpoints unpickle against its `models` package):
    python /workspace/run/bench/xemb/latent_shift.py --ckpt_root $HJEPA_HOME/ckpts/cube \
        --out logs/xemb/latent_shift.json [--scenes 300] [--perturbed 100] [--models hjepa_l3 lewm]

Random scenes (cube pose; gripper position, yaw) are drawn once and set up on every arm with the same
cube pose, the same gripper pose (IK per arm) and the same goal marker, so images of one scene differ
only in the arm. Each image goes through the released Cube encoders exactly as the planner encodes an
observation or goal (ImageNet normalisation, level 1 from pixels, each higher level from the level
below over its temporal window, a single frame padded by repetition). Distances are the planner's own
cost: squared L2 between latents (JEPA.criterion). Reported per model and level:

  arm_swap        distance between the UR5e image and the iiwa / Panda image of the same scene
  cube_<d>cm      distance when only the cube moves d cm, same arm (the scale the planner must resolve:
                  success is within 4 cm)
  gripper_5cm     distance when only the gripper moves 5 cm, same arm
  between_scenes  distance between two different random scenes, same arm (the latent's overall scale)
  goal_ranking    with a scene as goal, how often the planner's cost prefers "cube at goal, gripper 5 cm
                  off" (a success) over "gripper at goal, cube 4 cm off" (a failure), per arm
  same_scene_nn   how often an arm's image is nearest (in latent) to the UR5e image of the same scene
  probes          ridge regressions from latent to cube x, y and gripper x, y, z (cm RMSE):
                  trained on the UR5e and tested on each arm (does the UR5e reading still work?), and
                  trained and tested within each arm (is the information there at all?)
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())  # their h_jepa/ folder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

ARMS = ["ur5e", "iiwa14", "panda"]
IMAGENET = (np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32))
CUBE_SHIFTS = (0.01, 0.02, 0.04)
GRIPPER_SHIFT = 0.05


# --- scenes -------------------------------------------------------------------------------------
def sample_scenes(n, rng):
    scenes = []
    while len(scenes) < n:
        cube = np.array([rng.uniform(0.32, 0.53), rng.uniform(-0.28, 0.28)])
        grip = np.array([rng.uniform(0.27, 0.58), rng.uniform(-0.33, 0.33), rng.uniform(0.08, 0.30)])
        if grip[2] < 0.14 and np.linalg.norm(grip[:2] - cube) < 0.07:
            continue  # keep the fingers off the cube (no physics is stepped)
        scenes.append(dict(cube=cube, cube_yaw=rng.uniform(-np.pi / 4, np.pi / 4), grip=grip,
                           grip_yaw=rng.uniform(-np.pi, np.pi), dir=rng.uniform(0, 2 * np.pi)))
    return scenes


def shifted(xy, d, ang, lo=(0.30, -0.30), hi=(0.55, 0.30)):
    return np.clip(xy + d * np.array([np.cos(ang), np.sin(ang)]), lo, hi)


class Stage:
    """One arm's env, used only to pose and draw (no physics steps)."""

    def __init__(self, arm):
        from bench.xemb.make_tasks import make_env
        from ogbench.manipspace import lie
        self.lie = lie
        self.u = make_env(arm)
        self.cq, _ = self.u.cube_qpos_ids()
        self.cube_z = float(self.u._data.qpos[self.cq][2])
        self.gq = self.u.gripper_pose()[2]  # gripper opening as at reset (open)

    def draw(self, cube_xy, cube_yaw, grip, grip_yaw, goal_xy, goal_yaw):
        """Pose the arm and cube; returns (image, ok). ok: IK within 5 mm / 3 deg and joint limits."""
        import mujoco
        u, lie = self.u, self.lie
        rot = (lie.SO3.from_z_radians(grip_yaw) @ u._effector_down_rotation).as_matrix()
        pe, re, q = u.place_gripper(grip, rot, self.gq)
        ok = pe < 0.005 and re < np.radians(3) and u.joints_within_limits(q)
        quat = lambda y: np.array([np.cos(y / 2), 0, 0, np.sin(y / 2)])
        u._data.qpos[self.cq] = np.r_[cube_xy, self.cube_z, quat(cube_yaw)]
        u.set_target_pos(0, np.r_[goal_xy, self.cube_z], quat(goal_yaw))
        mujoco.mj_forward(u._model, u._data)
        return np.asarray(u.render()).copy(), ok


def render_all(scenes, n_pert):
    """images[arm][kind] -> (N, 224, 224, 3); ok[arm][kind] -> (N,) bool."""
    kinds = ["base"] + [f"cube_{int(100 * d)}cm" for d in CUBE_SHIFTS] + ["gripper_5cm"]
    images, ok = {}, {}
    for arm in ARMS:
        st = Stage(arm)
        images[arm] = {k: [] for k in kinds}
        ok[arm] = {k: [] for k in kinds}
        for i, s in enumerate(scenes):
            goal = (s["cube"], s["cube_yaw"])
            variants = {"base": (s["cube"], s["grip"])}
            if i < n_pert:
                for d in CUBE_SHIFTS:
                    variants[f"cube_{int(100 * d)}cm"] = (shifted(s["cube"], d, s["dir"]), s["grip"])
                g = s["grip"].copy()
                g[:2] = np.clip(g[:2] + GRIPPER_SHIFT * np.array([np.cos(s["dir"] + 2), np.sin(s["dir"] + 2)]),
                                (0.25, -0.35), (0.6, 0.35))
                variants["gripper_5cm"] = (s["cube"], g)
            for k, (cube_xy, grip) in variants.items():
                img, good = st.draw(cube_xy, s["cube_yaw"], grip, s["grip_yaw"], *goal)
                images[arm][k].append(img)
                ok[arm][k].append(good)
            if (i + 1) % 50 == 0:
                print(f"  {arm}: {i + 1}/{len(scenes)} scenes drawn", flush=True)
        images[arm] = {k: np.stack(v) for k, v in images[arm].items() if v}
        ok[arm] = {k: np.array(v) for k, v in ok[arm].items() if v}
    return images, ok


# --- encoders -----------------------------------------------------------------------------------
def load_levels(path):
    import torch
    m = torch.load(path, map_location="cpu", weights_only=False).eval()
    if hasattr(m, "get_level"):
        return [m.get_level(level) for level in range(1, m.num_levels + 1)]
    for sub in m.modules():  # a flat model: the module the planner scores with
        if hasattr(sub, "get_cost") and hasattr(sub, "encode"):
            return [sub.eval()]
    raise RuntimeError(f"no encoder found in {path}")


def encode(levels, imgs, batch=32):
    """Latents per level, (N, D), as the hierarchical planner encodes one observation or goal."""
    import torch
    out = [[] for _ in levels]
    mean, std = IMAGENET
    with torch.no_grad():
        for b in range(0, len(imgs), batch):
            x = (imgs[b:b + batch].astype(np.float32) / 255 - mean) / std
            enc = {"pixels": torch.from_numpy(x).permute(0, 3, 1, 2)[:, None].contiguous()}
            for li, jepa in enumerate(levels, start=1):
                key = "pixels" if li == 1 else f"embed_{li - 1}"
                if li > 1:
                    w = int(getattr(jepa, "temporal_window_size", 1))
                    xk = enc[key]
                    if xk.shape[1] < w:
                        xk = torch.cat([xk[:, :1].expand(-1, w - xk.shape[1], *xk.shape[2:]), xk], 1)
                    enc[key] = xk[:, -w:]
                o = jepa.encode(enc, key=key, chunk_temporal_inputs=li > 1)
                enc[f"embed_{li}"] = o["embed_0"]
                out[li - 1].append(o["embed_0"][:, -1].reshape(o["embed_0"].shape[0], -1).float().numpy())
    return [np.concatenate(o) for o in out]


# --- measures -----------------------------------------------------------------------------------
def sqdist(a, b):
    return ((a - b) ** 2).sum(-1)


def ridge_fit(X, Y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    Yc = Y - Y.mean(0)
    if Z.shape[1] <= Z.shape[0]:
        W = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ Yc)
    else:  # more latent dimensions than scenes: the same ridge in its dual form
        W = Z.T @ np.linalg.solve(Z @ Z.T + alpha * np.eye(Z.shape[0]), Yc)
    return lambda Xn: ((Xn - mu) / sd) @ W + Y.mean(0)


def probe(Xtr, Ytr, tests):
    """Ridge with alpha picked on a held-out fifth of the training set; RMSE (cm) on each test set."""
    k = int(0.8 * len(Xtr))
    alpha = min((10.0 ** p for p in range(-1, 5)),
                key=lambda a: np.mean((ridge_fit(Xtr[:k], Ytr[:k], a)(Xtr[k:]) - Ytr[k:]) ** 2))
    f = ridge_fit(Xtr, Ytr, alpha)
    return {name: 100 * float(np.sqrt(np.mean((f(X) - Y) ** 2))) for name, (X, Y) in tests.items()}


def measure(lat, ok, scenes, n_pert):
    """lat[arm][kind] -> (N, D) for one level."""
    valid = np.all([ok[a]["base"] for a in ARMS], axis=0)
    idx = np.where(valid)[0]
    r = {"scenes_used": int(len(idx))}
    med = lambda x: float(np.median(x)) if len(x) else None
    for arm in ARMS[1:]:
        r[f"arm_swap_{arm}"] = med(sqdist(lat["ur5e"]["base"][idx], lat[arm]["base"][idx]))
    pi = idx[idx < n_pert]
    rng = np.random.default_rng(0)
    for arm in ARMS:
        base = lat[arm]["base"]
        for d in CUBE_SHIFTS:
            k = f"cube_{int(100 * d)}cm"
            r[f"{k}_{arm}"] = med(sqdist(base[pi], lat[arm][k][pi]))
        g = pi[ok[arm]["gripper_5cm"][pi]]
        r[f"gripper_5cm_{arm}"] = med(sqdist(base[g], lat[arm]["gripper_5cm"][g]))
        perm = rng.permutation(idx)
        r[f"between_scenes_{arm}"] = med(sqdist(base[idx], base[perm]))
        # goal ranking: success-like (cube at goal, gripper off) should cost less than failure-like
        succ = sqdist(lat[arm]["gripper_5cm"][g], base[g])
        fail = sqdist(lat[arm]["cube_4cm"][g], base[g])
        r[f"goal_ranking_{arm}"] = float(np.mean(succ < fail)) if len(g) else None
        # same-scene nearest neighbour against the UR5e images
        A, B = lat[arm]["base"][idx], lat["ur5e"]["base"][idx]
        D = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
        r[f"same_scene_nn_{arm}"] = float(np.mean(D.argmin(1) == np.arange(len(idx))))
    # probes
    Y = {"cube_xy": np.stack([scenes[i]["cube"] for i in idx]),
         "gripper_xyz": np.stack([scenes[i]["grip"] for i in idx])}
    n_tr = int(0.7 * len(idx))
    tr, te = np.arange(n_tr), np.arange(n_tr, len(idx))
    for target, y in Y.items():
        X = {a: lat[a]["base"][idx] for a in ARMS}
        r[f"probe_{target}_from_ur5e"] = probe(X["ur5e"][tr], y[tr], {a: (X[a][te], y[te]) for a in ARMS})
        r[f"probe_{target}_within_arm"] = {a: probe(X[a][tr], y[tr], {a: (X[a][te], y[te])})[a] for a in ARMS}
    return r


def table(results):
    lines = ["# Latent shift: does the frozen planner see a new arm as a new scene?", "",
             "Distances are the planner's cost (squared L2 between latents), medians over scenes. "
             "Read the arm swap against the cube moves: the planner has to tell 1-4 cm of cube motion apart.", ""]
    for model, levels in results["models"].items():
        for lv, r in levels.items():
            lines += [f"## {model}, {lv} ({r['scenes_used']} scenes)", "",
                      "| | ur5e | iiwa14 | panda |", "|---|---|---|---|"]
            row = lambda name, key: f"| {name} | " + " | ".join(
                f"{r[key.format(a)]:.3g}" if r.get(key.format(a)) is not None else "–" for a in ARMS) + " |"
            lines.append("| arm swap (vs UR5e image of the same scene) | 0 | "
                         f"{r['arm_swap_iiwa14']:.3g} | {r['arm_swap_panda']:.3g} |")
            for d in CUBE_SHIFTS:
                lines.append(row(f"cube moved {int(100 * d)} cm", f"cube_{int(100 * d)}cm_{{}}"))
            lines += [row("gripper moved 5 cm", "gripper_5cm_{}"), row("two different scenes", "between_scenes_{}"),
                      row("goal ranking correct (fraction)", "goal_ranking_{}"),
                      row("nearest UR5e image is the same scene", "same_scene_nn_{}")]
            for t in ("cube_xy", "gripper_xyz"):
                a, b = r[f"probe_{t}_from_ur5e"], r[f"probe_{t}_within_arm"]
                lines.append(f"| {t} probe trained on UR5e, RMSE cm | " + " | ".join(f"{a[x]:.1f}" for x in ARMS) + " |")
                lines.append(f"| {t} probe trained on that arm, RMSE cm | " + " | ".join(f"{b[x]:.1f}" for x in ARMS) + " |")
            lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_root", required=True, help="folder with cube_<model>/seed<seed>/cube_<model>_object.ckpt")
    p.add_argument("--models", nargs="+", default=["hjepa_l3", "lewm"])
    p.add_argument("--seed", type=int, default=42, help="checkpoint seed")
    p.add_argument("--scenes", type=int, default=300)
    p.add_argument("--perturbed", type=int, default=100, help="scenes that also get cube / gripper moves")
    p.add_argument("--out", required=True, help="JSON; a .md table is written next to it")
    p.add_argument("--preview", default=None, help="PNG: a few scenes on every arm")
    a = p.parse_args()
    scenes = sample_scenes(a.scenes, np.random.default_rng(0))
    images, ok = render_all(scenes, min(a.perturbed, a.scenes))
    print("IK ok per arm:", {arm: int(ok[arm]["base"].sum()) for arm in ARMS}, flush=True)
    if a.preview:
        from PIL import Image
        rows = [np.concatenate([images[arm]["base"][i] for arm in ARMS], 1) for i in range(4)]
        Image.fromarray(np.concatenate(rows, 0)).save(a.preview)
    results = {"scenes": a.scenes, "perturbed": a.perturbed, "seed": a.seed, "models": {}}
    for model in a.models:
        levels = load_levels(os.path.join(a.ckpt_root, f"cube_{model}", f"seed{a.seed}", f"cube_{model}_object.ckpt"))
        lat = {arm: {k: encode(levels, v) for k, v in images[arm].items()} for arm in ARMS}
        results["models"][model] = {}
        for li in range(len(levels)):
            per = {arm: {k: v[li] for k, v in lat[arm].items()} for arm in ARMS}
            results["models"][model][f"level {li + 1}"] = measure(per, ok, scenes, min(a.perturbed, a.scenes))
        print(f"{model}: encoded ({len(levels)} levels)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    text = table(results)
    open(os.path.splitext(a.out)[0] + ".md", "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
