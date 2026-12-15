"""KUKA LBR iiwa 14 pushing a cube on a table, in MuJoCo (gymnasium env ``swm/IiwaPush-v0``).

The arm is MuJoCo Menagerie's ``kuka_iiwa_14`` (BSD-3, from Drake) with a round pusher tip on its
flange; there is no gripper. A 5 cm cube rests on the floor in front of it, seen by one fixed camera.

Action: 3 numbers in [-1, 1], the tip's displacement (x, y, z) this step, times 2 cm. Every 0.05 s
step (20 Hz, as in OGBench Cube) the tip target is clipped to the workspace, a damped least-squares
IK on the 7 joints keeps the tool pointing straight down (the spare degree of freedom is pulled
towards a home posture), and the joint position actuators track it for 25 physics steps of 2 ms.
Gravity is compensated, so the arm holds its pose. As in OGBench, the target is relative to where
the tip is now, and the arm lags its target (about 1.3 cm per step at full speed, 0.25 m/s).

The interface follows the authors' OGBCube env, so their World / eval.py and bench/harness.py drive
it the same way: set_state(qpos, qvel), set_target_pos(cube_id, pos, quat), _compute_successes()
(cube centre within 4 cm of the target), render() -> 224x224x3 uint8, compute_ob_info().
The target marker is invisible unless visualize_info=True: the goal is given as an image.
"""
import math
import os

import gymnasium as gym
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IIWA_XML = os.environ.get("IIWA_XML", os.path.join(HERE, "assets", "kuka_iiwa_14", "iiwa14.xml"))

CUBE_HALF = 0.025
CUBE_MASS = 0.3
ARM_KP, ARM_KV = 600.0, 30.0       # joint position actuators (Menagerie: 2000, 200). Softer: pressing on
                                   # the cube can't crush it into the floor and launch it; full speed ~0.25 m/s
TIP_RADIUS = 0.02
STEP_M = 0.02                      # tip displacement for action = 1
CONTROL_DT, PHYSICS_DT = 0.05, 0.002
SUCCESS_M = 0.04
# Tip workspace (the action can't leave it) and the sampling regions for resets and tasks.
TIP_BOUNDS = np.array([[0.42, -0.32, TIP_RADIUS + 0.002], [0.78, 0.32, 0.25]])
REACH_M = 0.78                     # max horizontal tip distance from the base with the tool vertical
TIP_START_BOUNDS = np.array([[0.45, -0.28, 0.08], [0.74, 0.28, 0.20]])
OBJECT_BOUNDS = np.array([[0.50, -0.22], [0.70, 0.22]])
HOME_Q = np.array([0.0, 0.55, 0.0, -1.55, 0.0, 1.05, 0.0])
DOWN = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])   # tool z axis pointing at the floor
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
CAMERA_POS, CAMERA_TARGET = np.array([1.0, -0.62, 0.72]), np.array([0.60, 0.09, 0.0])  # side-oblique


def clip_tip(p):
    """Keep a tip target inside the box workspace and within the arm's horizontal reach."""
    p = np.clip(np.asarray(p, dtype=np.float64), TIP_BOUNDS[0], TIP_BOUNDS[1])
    r = math.hypot(p[0], p[1])
    if r > REACH_M:
        p[:2] *= REACH_M / r
    return p


def yaw_of(quat_wxyz):
    w, x, y, z = quat_wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_from_yaw(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _xyaxes(pos, target):
    z = pos - target
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    return np.concatenate([x, np.cross(z, x)])


def build_model():
    spec = mujoco.MjSpec.from_file(IIWA_XML)
    spec.option.timestep = PHYSICS_DT
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.4, 0.4, 0.4]
    for act in spec.actuators:
        act.gainprm[0] = ARM_KP
        act.biasprm[1], act.biasprm[2] = -ARM_KP, -ARM_KV
    for b in spec.bodies:  # hold the arm up: no sag from position control under gravity
        if b.name.startswith("link") or b.name == "base":
            b.gravcomp = 1.0

    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.56, 0.60, 0.66], rgb2=[0.47, 0.51, 0.57], width=512, height=512)
    mat = spec.add_material(name="grid", texrepeat=[10, 10], reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name

    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], material="grid",
                friction=[0.6, 0.005, 0.0001])
    wb.add_light(pos=[0.6, 0.0, 1.6], dir=[0, 0, -1], diffuse=[0.45, 0.45, 0.45], castshadow=True)
    wb.add_camera(name="front", pos=CAMERA_POS, xyaxes=_xyaxes(CAMERA_POS, CAMERA_TARGET), fovy=48)

    tool = spec.body("link7").add_body(name="tool", pos=[0, 0, 0.045], gravcomp=1.0)
    tool.add_geom(name="rod", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.014, 0.05], pos=[0, 0, 0.05],
                  rgba=[0.25, 0.25, 0.28, 1], mass=0.15)
    tool.add_geom(name="tip", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[TIP_RADIUS], pos=[0, 0, 0.12],
                  rgba=[0.15, 0.15, 0.17, 1], mass=0.05, friction=[0.4, 0.005, 0.0001])
    tool.add_site(name="tip", pos=[0, 0, 0.12], size=[0.005], group=4, rgba=[0, 0, 0, 0])

    cube = wb.add_body(name="cube", pos=[0.55, 0, CUBE_HALF])
    cube.add_freejoint(name="cube_joint")
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, mass=CUBE_MASS,
                  rgba=[0.95, 0.25, 0.20, 1], friction=[0.6, 0.005, 0.0001])

    target = wb.add_body(name="target", mocap=True, pos=[0.6, 0, CUBE_HALF])
    target.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3,
                    rgba=[0.9, 0.3, 0.25, 0.0], contype=0, conaffinity=0)
    return spec.compile()


class IiwaPushEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, width=224, height=224, terminate_at_goal=True, visualize_info=False, **_):
        self._model = build_model()
        self._data = mujoco.MjData(self._model)
        self._ik_data = mujoco.MjData(self._model)
        m = self._model
        self._arm_q = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS])
        self._arm_v = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS])
        self._q_lo, self._q_hi = m.jnt_range[[m.joint(j).id for j in ARM_JOINTS]].T
        self._cube_q = int(m.joint("cube_joint").qposadr[0])
        self._cube_v = int(m.joint("cube_joint").dofadr[0])
        self._tip = m.site("tip").id
        self._mocap = int(m.body("target").mocapid[0])
        self._n_sub = int(round(CONTROL_DT / PHYSICS_DT))
        self._w, self._h = width, height
        self._renderer = None
        self._terminate_at_goal = terminate_at_goal
        if visualize_info:
            m.geom("target").rgba[3] = 0.35
        self._target_pos = np.array([0.6, 0.0, CUBE_HALF])
        self._target_quat = np.array([1.0, 0, 0, 0])
        self._success = False
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (24,), np.float32)

    # ---- kinematics -------------------------------------------------------------------------
    def tip_pos(self, data=None):
        return (data or self._data).site_xpos[self._tip].copy()

    def ik(self, target, q0, iters=12, damping=0.03, null_gain=0.15):
        """Joint angles that put the tip at `target` with the tool pointing down (from q0)."""
        d, m = self._ik_data, self._model
        d.qpos[:] = self._data.qpos
        q = np.array(q0, dtype=np.float64)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[self._arm_q] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.site_xmat[self._tip].reshape(3, 3)
            err = np.concatenate([target - d.site_xpos[self._tip],
                                  0.5 * sum(np.cross(R[:, k], DOWN[:, k]) for k in range(3))])
            if np.linalg.norm(err) < 1e-4:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, self._tip)
            J = np.vstack([jacp[:, self._arm_v], jacr[:, self._arm_v]])
            JJt = J @ J.T + damping ** 2 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, err)
            null = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
            dq += null @ (null_gain * (HOME_Q - q))
            q = np.clip(q + dq, self._q_lo, self._q_hi)
        return q

    def place_arm(self, tip_target):
        """Teleport the arm so the tip sits at tip_target (used for resets and task generation)."""
        q = HOME_Q.copy()
        for _ in range(4):
            q = self.ik(np.asarray(tip_target, float), q, iters=50)
        self._data.qpos[self._arm_q] = q
        self._data.qvel[self._arm_v] = 0
        self._data.ctrl[:] = q
        mujoco.mj_forward(self._model, self._data)

    def set_cube(self, xy, yaw):
        self._data.qpos[self._cube_q:self._cube_q + 3] = [xy[0], xy[1], CUBE_HALF]
        self._data.qpos[self._cube_q + 3:self._cube_q + 7] = quat_from_yaw(yaw)
        self._data.qvel[self._cube_v:self._cube_v + 6] = 0
        mujoco.mj_forward(self._model, self._data)

    def cube_pose(self):
        q = self._data.qpos[self._cube_q:self._cube_q + 7]
        return q[:3].copy(), q[3:].copy()

    # ---- the OGBCube-style interface --------------------------------------------------------
    def set_state(self, qpos, qvel):
        self._data.qpos[:] = qpos
        self._data.qvel[:] = qvel
        self._data.ctrl[:] = np.asarray(qpos)[self._arm_q]
        mujoco.mj_forward(self._model, self._data)
        self._success = self._compute_successes()[0]

    def set_target_pos(self, cube_id=0, target_pos=None, target_quat=None):
        self._target_pos = np.asarray(target_pos, dtype=np.float64).copy()
        if target_quat is not None:
            self._target_quat = np.asarray(target_quat, dtype=np.float64).copy()
        self._data.mocap_pos[self._mocap] = self._target_pos
        self._data.mocap_quat[self._mocap] = self._target_quat
        mujoco.mj_forward(self._model, self._data)
        self._success = self._compute_successes()[0]

    def _compute_successes(self):
        return [bool(np.linalg.norm(self.cube_pose()[0] - self._target_pos) <= SUCCESS_M)]

    def compute_ob_info(self):
        pos, quat = self.cube_pose()
        return {
            "proprio/tip_pos": self.tip_pos(),
            "proprio/joint_pos": self._data.qpos[self._arm_q].copy(),
            "proprio/joint_vel": self._data.qvel[self._arm_v].copy(),
            "privileged/block_0_pos": pos,
            "privileged/block_0_quat": quat,
            "privileged/block_0_yaw": np.array([yaw_of(quat)]),
        }

    def compute_observation(self):
        i = self.compute_ob_info()
        return np.concatenate([i["proprio/joint_pos"], i["proprio/joint_vel"], i["proprio/tip_pos"],
                               i["privileged/block_0_pos"], i["privileged/block_0_quat"]]).astype(np.float32)

    def _info(self):
        pos, _ = self.cube_pose()
        return {"success": self._success, "proprio": self.tip_pos().astype(np.float32),
                "block_pos": pos.astype(np.float32)}

    # ---- gymnasium ----------------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        mujoco.mj_resetData(self._model, self._data)
        self.set_cube(rng.uniform(*OBJECT_BOUNDS), rng.uniform(-math.pi / 4, math.pi / 4))
        self.place_arm(clip_tip(rng.uniform(*TIP_START_BOUNDS)))
        goal = rng.uniform(*OBJECT_BOUNDS)
        self.set_target_pos(0, [goal[0], goal[1], CUBE_HALF], quat_from_yaw(rng.uniform(-math.pi / 4, math.pi / 4)))
        return self.compute_observation(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(3), -1, 1)
        target = clip_tip(self.tip_pos() + STEP_M * a)
        self._data.ctrl[:] = self.ik(target, self._data.qpos[self._arm_q])
        for _ in range(self._n_sub):
            mujoco.mj_step(self._model, self._data)
        self._success = self._compute_successes()[0]
        reward = -float(np.linalg.norm(self.cube_pose()[0] - self._target_pos))
        terminated = bool(self._success and self._terminate_at_goal)
        return self.compute_observation(), reward, terminated, False, self._info()

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self._model, self._h, self._w)
        self._renderer.update_scene(self._data, camera="front")
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


if "swm/IiwaPush-v0" not in gym.registry:
    gym.register(id="swm/IiwaPush-v0", entry_point="bench.iiwa.env:IiwaPushEnv")
