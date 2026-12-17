"""What a goal-image VLA sees on Cube, shared by the dataset converter and the evaluation client,
so training and evaluation build inputs the same way. Standard library + numpy only."""
import numpy as np

# One fixed instruction: the goal is given as an image, not in words.
PROMPT = "pick up the cube and put it where it is in the goal image"
STATE_DIM = 5
ACTION_DIM = 5
FPS = 20  # OGBench manipulation control step: 0.05 s


def state_vector(effector_pos, effector_yaw, gripper_opening):
    """Proprioception only (no cube or goal pose): end-effector x, y, z, yaw, gripper closure."""
    return np.concatenate([np.asarray(effector_pos, np.float32).reshape(3),
                           np.asarray(effector_yaw, np.float32).reshape(1),
                           np.asarray(gripper_opening, np.float32).reshape(1)])


def state_from_env(state):
    """From the harness's obs['state'] (env.compute_ob_info() keys)."""
    return state_vector(state["proprio/effector_pos"], state["proprio/effector_yaw"],
                        state["proprio/gripper_opening"])
