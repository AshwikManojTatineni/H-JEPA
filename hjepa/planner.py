"""Hierarchical gradient-based planning (paper §2.2, §E).

Every active level optimises S candidate action sequences with AdamW by differentiating through
its latent rollout (at most `iters` steps, early stop when the best cost stalls) and keeps the
lowest-cost candidate.
- Level 1 candidates start from N(0, 1) in normalised action space.
- Upper levels have no native bounds: candidates start from a per-dimension Gaussian fitted to the
  last training macro-actions (one candidate at its mean) and are clipped to that sample's
  2nd-98th percentiles after every step.
- Top level: cost to the goal (Eq. 4), on the last predicted state (last two at level 1).
- Lower levels: match their rollout, lifted through E^(l+1), to the subgoals predicted above (Eq. 6):
  K = min(floor(H_l / s), H_{l+1}) subgoals, terminal weight 1 and beta for the intermediate ones.
Planning context is c=1: each predictor step conditions on the latest (observed or predicted) state.

Execution (§E): replan from scratch every `commit` level-1 blocks. At each replan the horizon of
level l is min(H_l, ceil(remaining env steps / env steps per level-l step)); an upper level whose
horizon falls to one is skipped, and the goal cost then stays in the highest skipped level's space
(`goal_space: highest`, FourRoom/AntMaze) or uses the active level's own (`goal_space: own`).
"""
import math
import time

import numpy as np
import torch


class Planner:
    def __init__(self, model, cfg, device):
        self.m, self.cfg, self.dev = model, cfg, device
        self.L = model.levels
        self.s = model.stride
        self.fs = model.cfg["frameskip"]
        self.A = model.cfg["action_dim"]
        self.priors = {}
        for l in range(1, self.L):
            bank = model.macro_prior(l).float()
            self.priors[l] = (bank.mean(0), bank.std(0) + 1e-6,
                              torch.quantile(bank, 0.02, 0), torch.quantile(bank, 0.98, 0))

    # ------------------------------------------------------------------------------------------
    def rollout(self, l, z0, acts):
        """z0 (D,), acts (S, H, A_l) -> predicted states (S, H, D)."""
        a = self.m.act[0](acts) if l == 0 else acts
        z = z0.expand(acts.shape[0], -1)
        out = []
        for h in range(acts.shape[1]):
            z = self.m.pred[l].step(z, a[:, h])
            out.append(z)
        return torch.stack(out, 1)

    def init(self, l, S, H, gen):
        if l == 0:
            return torch.randn(S, H, self.m.prim_dim, generator=gen, device=self.dev) * self.cfg.get("init_scale", 1.0)
        mu, sd, _, _ = self.priors[l]
        x = mu + sd * torch.randn(S, H, len(mu), generator=gen, device=self.dev) * self.cfg.get("init_scale", 1.0)
        x[0] = mu
        return x

    def solve(self, l, z0, H, cost_fn, gen):
        S = self.cfg["samples"][l]
        lr = self.cfg["lr"][l]
        x = self.init(l, S, H, gen).requires_grad_(True)
        opt = torch.optim.AdamW([x], lr=lr, weight_decay=0.0)
        best, best_x, stall = float("inf"), None, 0
        tol, patience = self.cfg.get("tol", 1e-4), self.cfg.get("patience", 10)
        for _ in range(self.cfg.get("iters", 90)):
            zs = self.rollout(l, z0, x)
            c = cost_fn(zs, x)
            i = int(torch.argmin(c))
            ci = float(c[i].detach())
            if ci < best - tol * max(1.0, abs(best) if best < float("inf") else 1.0):
                best, best_x, stall = ci, x[i].detach().clone(), 0
            else:
                stall += 1
                if stall >= patience:
                    break
            opt.zero_grad(set_to_none=True)
            c.sum().backward()
            opt.step()
            with torch.no_grad():
                if l > 0:
                    if self.cfg.get("upper_noise", 0.0) > 0:
                        x.add_(torch.randn(x.shape, generator=gen, device=self.dev) * self.cfg["upper_noise"])
                    _, _, lo, hi = self.priors[l]
                    x.copy_(torch.maximum(torch.minimum(x, hi), lo))
                elif self.cfg.get("clip_l1") is not None:
                    x.clamp_(-self.cfg["clip_l1"], self.cfg["clip_l1"])
        with torch.no_grad():
            z_best = self.rollout(l, z0, best_x[None])[0]
        return best_x, z_best, best

    # ------------------------------------------------------------------------------------------
    def plan(self, z_now, g, horizons, gen, flat_cost_level=None):
        """z_now, g: per-level latents of the current observation and the goal.
        horizons: effective horizon per level for this call. Returns level-1 actions (H1, prim).
        flat_cost_level: plan with level 1 only, scoring the goal in level k's space (Table 1)."""
        L, s = self.L, self.s
        if flat_cost_level is not None:
            active, top, goal_lv = [0], 0, flat_cost_level
        else:
            active = [0] + [l for l in range(1, L) if horizons[l] > 1]
            top = max(active)
            goal_lv = top
            if top < L - 1 and self.cfg.get("goal_space", "own") == "highest":
                goal_lv = L - 1

        sub, actions, first_macro = None, None, {}
        beta = self.cfg.get("beta", 0.5)
        for l in sorted(active, reverse=True):
            H = horizons[l]
            if l == top:
                gk = g[goal_lv]

                def cost(zs, x, l=l):
                    q = 2 if (l == 0 and zs.shape[1] >= 2) else 1
                    z = self.m.lift(zs[:, -q:], l, goal_lv)
                    return ((z - gk) ** 2).sum(-1).mean(-1)
            else:
                up = min(a for a in active if a > l)
                span = s ** (up - l)
                K = max(1, min(H // span, sub.shape[0]))
                targets = sub[:K]
                w = torch.full((K,), beta, device=self.dev)
                w[-1] = 1.0
                mm = self.cfg.get("macro_match", 0.0)

                def cost(zs, x, l=l, up=up, K=K, span=span, targets=targets, w=w, mm=mm):
                    idx = torch.arange(1, K + 1, device=self.dev) * span - 1
                    lifted = self.m.lift(zs[:, idx], l, up)
                    c = (((lifted - targets) ** 2).sum(-1) * w).sum(-1)
                    if mm > 0 and l == 0 and up == 1 and x.shape[1] >= s:
                        pooled = self.m.act[1](self.m.act[0](x[:, :s]))[:, 0]
                        c = c + mm * ((pooled - first_macro[1]) ** 2).sum(-1)
                    return c
            best_x, z_best, _ = self.solve(l, z_now[l], H, cost, gen)
            sub, actions = z_best, best_x
            first_macro[l] = best_x[0]
        return actions

    # ------------------------------------------------------------------------------------------
    def horizons(self, remaining, H_cfg):
        out = []
        for l in range(self.L):
            span = self.fs * self.s**l
            out.append(max(1, min(H_cfg[l], math.ceil(remaining / span))))
        return out

    def run_episode(self, env, task, budget, seed=0, count_flops=False, flat_cost_level=None):
        gen = torch.Generator(device=self.dev).manual_seed(seed)
        obs, goal = env.reset(task)
        g = self.m.encode_all(*self._pix(goal))
        t, calls, flops, t0 = 0, 0, 0, time.time()
        H_cfg = self.cfg["horizon"]
        commit = self.cfg.get("commit", 2)
        done = env.success()
        while t < budget and not done:
            z_now = self.m.encode_all(*self._pix(obs))
            hz = self.horizons(budget - t, H_cfg)
            if count_flops:
                from torch.utils.flop_counter import FlopCounterMode
                with FlopCounterMode(display=False) as fc:
                    acts = self.plan([z[0] for z in z_now], [x[0] for x in g], hz, gen, flat_cost_level)
                flops += fc.get_total_flops()
            else:
                acts = self.plan([z[0] for z in z_now], [x[0] for x in g], hz, gen, flat_cost_level)
            calls += 1
            blocks = acts[:commit].detach().reshape(-1, self.fs, self.A)
            blocks = blocks * self.m.act_std + self.m.act_mean
            for blk in blocks:
                for a in blk.cpu().numpy():
                    obs = env.step(a)
                    t += 1
                    if env.success():
                        done = True
                        break
                    if t >= budget:
                        break
                if done or t >= budget:
                    break
        return {"success": bool(done), "steps": t, "replans": calls, "tflops": flops / 1e12,
                "seconds": time.time() - t0}

    def _pix(self, o):
        pix = torch.as_tensor(o["pixels"], device=self.dev)[None]
        prop = o.get("proprio")
        prop = None if prop is None else torch.as_tensor(prop, device=self.dev, dtype=torch.float32)[None]
        return pix, prop
