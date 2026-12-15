"""What a goal-image VLA sees, shared by the dataset converters and the evaluation client, so training
and evaluation build inputs the same way. Standard library + numpy only.

The robot comes from VLA_ROBOT (default cube), which the job scripts set for the converter, the openpi
trainer/server and the benchmark client alike:
  cube  OGBench Cube (UR5e + gripper): state = effector x, y, z, yaw, gripper closure; 5-D actions.
  iiwa  KUKA iiwa 14 pushing (bench/iiwa): state = tool-tip x, y, z; 3-D actions (tip displacement).
Proprioception only in both: no cube or goal pose.
"""
import os

import numpy as np

ROBOT = os.environ.get("VLA_ROBOT", "cube")
if ROBOT not in ("cube", "iiwa"):
    raise ValueError(f"VLA_ROBOT={ROBOT!r}: expected cube or iiwa")
FPS = 20  # control step 0.05 s on both robots

# One fixed instruction per robot: the goal is given as an image, not in words.
if ROBOT == "cube":
    PROMPT = "pick up the cube and put it where it is in the goal image"
    STATE_DIM, ACTION_DIM = 5, 5
else:
    PROMPT = "push the cube to where it is in the goal image"
    STATE_DIM, ACTION_DIM = 3, 3


def state_vector(effector_pos, effector_yaw, gripper_opening):
    """Cube: end-effector x, y, z, yaw, gripper closure."""
    return np.concatenate([np.asarray(effector_pos, np.float32).reshape(3),
                           np.asarray(effector_yaw, np.float32).reshape(1),
                           np.asarray(gripper_opening, np.float32).reshape(1)])


def state_from_env(state):
    """From the harness's obs['state'] (env.compute_ob_info() keys)."""
    if ROBOT == "iiwa":
        return np.asarray(state["proprio/tip_pos"], np.float32).reshape(3)
    return state_vector(state["proprio/effector_pos"], state["proprio/effector_yaw"],
                        state["proprio/gripper_opening"])
