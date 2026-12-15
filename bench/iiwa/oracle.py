"""Scripted pusher for the iiwa 14 cube task: an upper reference that reads the true cube and goal poses.

Closed loop, every step: if the tip is lined up behind the cube (on the far side from the goal, at
cube height) it pushes towards the goal, steering back onto the cube-goal line; otherwise it lifts,
moves over to the point behind the cube, and comes down. Cube rotation is ignored (success is the
cube's position only).
"""
import numpy as np

from bench.iiwa.env import CUBE_HALF, STEP_M, TIP_RADIUS, clip_tip

PUSH_Z = CUBE_HALF + 0.003         # tip centre at about the cube's mid-height
CLEAR_Z = 0.075                    # travel height over the cube (tip bottom clears its top)
BEHIND = CUBE_HALF + TIP_RADIUS + 0.012


def oracle_action(tip, cube_xy, goal_xy):
    e = np.asarray(goal_xy, float) - cube_xy
    dist = np.linalg.norm(e)
    if dist < 1e-3:
        return np.zeros(3, np.float32)
    d = e / dist
    behind = cube_xy - d * BEHIND
    r = tip[:2] - cube_xy
    along = float(r @ d)               # < 0: tip is on the far side of the cube from the goal
    lateral = r - along * d
    low = tip[2] < PUSH_Z + 0.025
    if low and along < -(CUBE_HALF + 0.005) and np.linalg.norm(lateral) < 0.02:
        # behind the cube and roughly lined up: push towards the goal, steering back onto the line
        xy = tip[:2] + d * min(0.02, dist + 0.01) - 0.8 * lateral
        target = np.array([xy[0], xy[1], PUSH_Z])
    elif low and along < -(BEHIND - 0.01):
        # behind the cube's back face but off the line: slide sideways at push height
        target = np.array([behind[0], behind[1], PUSH_Z])
    else:
        horiz = np.linalg.norm(tip[:2] - behind)
        near_cube = np.linalg.norm(r) < BEHIND + 0.03
        if horiz < 0.012:
            target = np.array([behind[0], behind[1], PUSH_Z])                 # come down behind it
        elif near_cube and tip[2] < CLEAR_Z - 0.01:
            target = np.array([tip[0] - 0.3 * r[0], tip[1] - 0.3 * r[1], CLEAR_Z])  # back off and lift
        else:
            target = np.array([behind[0], behind[1], CLEAR_Z if near_cube or horiz < 0.06 else tip[2]])
            if not near_cube and horiz >= 0.06:
                target[2] = max(CLEAR_Z, min(tip[2], 0.12))                   # travel, heading down
    target = clip_tip(target)
    return np.clip((target - tip) / STEP_M, -1, 1).astype(np.float32)


class IiwaOraclePolicy:
    """Harness policy (bench/harness.py --env iiwa --policy oracle)."""
    def __init__(self, env):
        pass

    def reset(self, meta):
        pass

    def act(self, obs):
        s = obs["state"]
        return oracle_action(s["proprio/tip_pos"], s["privileged/block_0_pos"][:2],
                             s["privileged/target_block_pos"][:2])
