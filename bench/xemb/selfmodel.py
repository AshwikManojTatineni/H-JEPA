"""Scenario B: a body model the arm learns from its own motor babbling (docs/cross_embodiment.md, section 5B).

    python bench/xemb/selfmodel.py --arm panda --out selfmodel/selfmodel_panda.npz [--random 500]

The low-level layer must turn gripper targets into joint targets without the arm's model file. Here the
arm learns its own forward kinematics:

1. Babbling: the arm moves its own joints (the motors it has) and holds each pose while the gripper is
   measured. First each joint alone, a few steps either side of the start pose; then random poses of all
   joints together. Poses that would put the gripper under 3 cm are skipped (a real arm would hit the
   table).
2. Measurement: the gripper's pose (position and orientation of the pinch point). In this round the
   sensor is the simulator's true pose plus Gaussian noise (1 mm, 0.3 degrees), standing in for the
   camera gripper tracker that comes with phase C. The noise level is a parameter.
3. Fit: a serial chain in product-of-exponentials form, T(q) = exp([S1](q1-q1_0)) ... exp([Sn](qn-qn_0)) M,
   with one screw axis S per joint (the joint count is the number of encoders) and the gripper's pose M at
   the start pose. Each S starts from its own one-joint wiggles (the matrix log of the pose change), then
   all S and M are refined together by least squares on the random poses.
4. Check: forward-kinematics error on held-out babbled poses (mm, degrees).

BodyModel then gives forward kinematics and damped-least-squares IK (the same iteration as OGBench's
DiffIKController) for the low-level layer in env.py (low_level="selfmodel"). The arm's joint encoders
and the gripper's own opening sensor are read as usual; nothing reads the arm's model file.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

ROT_WEIGHT = 0.1  # metres per radian in the fit residual (1 degree weighs like 1.7 mm)


# --- SE(3) helpers --------------------------------------------------------------------------------
def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def exp_twist(S, th):
    """exp([S] th) for a twist S = (w, v); w need not be unit length."""
    w, v = np.asarray(S[:3], float), np.asarray(S[3:], float)
    k = np.linalg.norm(w)
    T = np.eye(4)
    if k < 1e-9:  # pure translation
        T[:3, 3] = v * th
        return T
    w, v, th = w / k, v / k, th * k
    W = hat(w)
    T[:3, :3] = np.eye(3) + np.sin(th) * W + (1 - np.cos(th)) * W @ W
    T[:3, 3] = (np.eye(3) * th + (1 - np.cos(th)) * W + (th - np.sin(th)) * W @ W) @ v
    return T


def log_se3(T):
    """Twist xi = (w th, v th) with exp([xi]) = T."""
    rv = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    th = np.linalg.norm(rv)
    if th < 1e-9:
        return np.r_[np.zeros(3), T[:3, 3]]
    w = rv / th
    W = hat(w)
    G = np.eye(3) * th + (1 - np.cos(th)) * W + (th - np.sin(th)) * W @ W
    return np.r_[rv, np.linalg.solve(G, T[:3, 3]) * th]


def adjoint(T):
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, 3:] = R
    A[3:, :3] = hat(p) @ R
    return A


def pose(pos, rot):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot, pos
    return T


# --- the learned body -----------------------------------------------------------------------------
class BodyModel:
    """Forward kinematics and IK of a serial arm from its fitted screw axes."""

    def __init__(self, S, M, q0):
        self.S, self.M, self.q0 = np.asarray(S, float), np.asarray(M, float), np.asarray(q0, float)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["S"], z["M"], z["q0"])

    def save(self, path):
        np.savez(path, S=self.S, M=self.M, q0=self.q0)

    def fk(self, q):
        T = np.eye(4)
        for S, th in zip(self.S, np.asarray(q, float) - self.q0):
            T = T @ exp_twist(S, th)
        return T @ self.M

    def jacobian(self, q):
        """6 x n: rows 0-2 linear velocity of the pinch point, rows 3-5 angular velocity (world frame)."""
        T = np.eye(4)
        cols = []
        for S, th in zip(self.S, np.asarray(q, float) - self.q0):
            cols.append(adjoint(T) @ S)
            T = T @ exp_twist(S, th)
        p = (T @ self.M)[:3, 3]
        J = np.zeros((6, len(cols)))
        for i, c in enumerate(cols):
            w, v = c[:3], c[3:]
            J[:3, i] = v + np.cross(w, p)
            J[3:, i] = w
        return J

    def ik(self, pos, rot, q, iters=20, damping=1e-12, max_step=np.radians(45), pos_thresh=1e-4, ori_thresh=1e-4):
        """OGBench DiffIKController's iteration, on this model: damped least squares from the current q."""
        q = np.asarray(q, float).copy()
        for _ in range(iters):
            T = self.fk(q)
            err = np.r_[pos - T[:3, 3], Rotation.from_matrix(rot @ T[:3, :3].T).as_rotvec()]
            if np.linalg.norm(err[:3]) <= pos_thresh and np.linalg.norm(err[3:]) <= ori_thresh:
                break
            J = self.jacobian(q)
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err)
            m = np.max(np.abs(dq))
            if m > max_step:
                dq *= max_step / m
            q += dq
        return q


# --- babbling and fitting -------------------------------------------------------------------------
def babble(u, rng, n_random, wiggles=(-0.3, -0.15, 0.15, 0.3), spread=0.7, noise_mm=1.0, noise_deg=0.3, home_reps=5):
    """Joint angles and noisy gripper poses. u: an XembCubeEnv (unwrapped), used as the physical arm."""
    import mujoco
    ids = u._arm_joint_ids
    lo, hi = u._model.jnt_range[ids].T
    q0 = np.asarray(u._home_qpos, float)

    def measure(q):
        u._data.qpos[ids] = q
        mujoco.mj_forward(u._model, u._data)
        p = u._data.site_xpos[u._pinch_site_id].copy()
        R = u._data.site_xmat[u._pinch_site_id].reshape(3, 3).copy()
        if p[2] < 0.03:
            return None
        p_m = p + rng.normal(0, noise_mm / 1000, 3)
        R_m = Rotation.from_rotvec(rng.normal(0, np.radians(noise_deg), 3)).as_matrix() @ R
        return pose(p_m, R_m), pose(p, R)

    samples = {"home": [], "single": [], "random": []}
    for _ in range(home_reps):
        samples["home"].append((q0.copy(), *measure(q0)))
    for i in range(len(q0)):
        for d in wiggles:
            q = q0.copy()
            q[i] = np.clip(q[i] + d, lo[i], hi[i])
            m = measure(q)
            if m is not None:
                samples["single"].append((q, *m, i))
    while len(samples["random"]) < n_random:
        q = np.clip(q0 + rng.uniform(-spread, spread, len(q0)), lo, hi)
        m = measure(q)
        if m is not None:
            samples["random"].append((q, *m))
    return q0, samples


def initial_guess(q0, samples):
    """M from the home measurements; each S from its own one-joint wiggles (log of the pose change)."""
    Ts = [s[1] for s in samples["home"]]
    M = pose(np.mean([T[:3, 3] for T in Ts], 0), Rotation.from_matrix([T[:3, :3] for T in Ts]).mean().as_matrix())
    Minv = np.linalg.inv(M)
    S = np.zeros((len(q0), 6))
    for i in range(len(q0)):
        est = [log_se3(T @ Minv) / (q[i] - q0[i]) for q, T, _, j in samples["single"] if j == i and abs(q[i] - q0[i]) > 1e-6]
        S[i] = np.mean(est, 0) if est else np.r_[0, 0, 1, 0, 0, 0]
    return S, M


def fit(q0, samples, max_nfev=200):
    S0, M0 = initial_guess(q0, samples)
    data = [(q, T) for q, T, *_ in samples["random"] + samples["single"]] + [(q, T) for q, T, _ in samples["home"]]
    n = len(q0)

    def unpack(x):
        S = x[:6 * n].reshape(n, 6)
        M = pose(M0[:3, 3] + x[6 * n + 3:], Rotation.from_rotvec(x[6 * n:6 * n + 3]).as_matrix() @ M0[:3, :3])
        return S, M

    def residual(x):
        model = BodyModel(*unpack(x), q0)
        r = []
        for q, T in data:
            P = model.fk(q)
            r.append(P[:3, 3] - T[:3, 3])
            r.append(ROT_WEIGHT * Rotation.from_matrix(P[:3, :3] @ T[:3, :3].T).as_rotvec())
        return np.concatenate(r)

    x0 = np.r_[S0.ravel(), np.zeros(6)]
    sol = least_squares(residual, x0, method="trf", x_scale="jac", max_nfev=max_nfev)
    return BodyModel(*unpack(sol.x), q0), BodyModel(S0, M0, q0), sol


def fk_errors(model, pairs):
    """Position (mm) and orientation (deg) error of the model against true poses."""
    pe, re = [], []
    for q, T in pairs:
        P = model.fk(q)
        pe.append(1000 * np.linalg.norm(P[:3, 3] - T[:3, 3]))
        re.append(np.degrees(np.linalg.norm(Rotation.from_matrix(P[:3, :3] @ T[:3, :3].T).as_rotvec())))
    return {"pos_mm_mean": float(np.mean(pe)), "pos_mm_p95": float(np.percentile(pe, 95)),
            "rot_deg_mean": float(np.mean(re)), "rot_deg_p95": float(np.percentile(re, 95))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["ur5e", "iiwa14", "panda"])
    p.add_argument("--out", required=True, help=".npz body model; a .json report is written next to it")
    p.add_argument("--random", type=int, default=500, help="random babbling poses (a fifth held out)")
    p.add_argument("--noise_mm", type=float, default=1.0)
    p.add_argument("--noise_deg", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    from bench.xemb.make_tasks import make_env
    t0 = time.time()
    u = make_env(a.arm)
    rng = np.random.default_rng(a.seed)
    q0, samples = babble(u, rng, a.random, noise_mm=a.noise_mm, noise_deg=a.noise_deg)
    n_test = len(samples["random"]) // 5
    test = samples["random"][:n_test]
    samples["random"] = samples["random"][n_test:]
    model, init, sol = fit(q0, samples)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    model.save(a.out)
    held_out = [(q, Ttrue) for q, _, Ttrue in test]
    report = {
        "arm": a.arm, "joints": int(len(q0)),
        "babbling": {"home": len(samples["home"]), "one_joint": len(samples["single"]),
                     "random_fit": len(samples["random"]), "random_held_out": n_test},
        "sensor_noise": {"mm": a.noise_mm, "deg": a.noise_deg},
        "held_out_fk_error_initial": fk_errors(init, held_out),
        "held_out_fk_error_fitted": fk_errors(model, held_out),
        "fit_cost": float(sol.cost), "minutes": (time.time() - t0) / 60,
    }
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(report, f, indent=1)
    e = report["held_out_fk_error_fitted"]
    print(f"{a.arm}: body model fitted from {sum(map(len, samples.values()))} babbled poses; held-out "
          f"gripper error {e['pos_mm_mean']:.2f} mm / {e['rot_deg_mean']:.2f} deg "
          f"(from the one-joint start: {report['held_out_fk_error_initial']['pos_mm_mean']:.1f} mm)", flush=True)


if __name__ == "__main__":
    main()
