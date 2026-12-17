"""The authors' OGBench Cube environment with the arm swapped (docs/cross_embodiment.md, sections 4-5).

    gym.make("bench.xemb.env:swm/XembCube-iiwa14-v0", env_type="single", ob_type="states", ...)

Everything the frozen planner sees or relies on stays as in `swm/OGBCube-v0`, the environment the
released Cube checkpoints were trained and evaluated in: table, floor, lights, cube, the `front_pixels`
camera, the Robotiq 2F-85 gripper and its colours, the 5-D command (gripper move, yaw, open/close) and
its scaling, the workspace box and the 25 x 2 ms physics steps per command. Only the arm between the
floor and the gripper changes:

    ur5e     OGBench's own UR5e, untouched (the code path is the authors')
    iiwa14   KUKA LBR iiwa 14 from MuJoCo Menagerie
    panda    Franka Emika Panda from MuJoCo Menagerie (arm without its hand)

Low-level layer (the only part that changes between scenarios):
  low_level="known"      scenario A: OGBench's own `set_control`, whose differential IK is built from the
                         attached arm's model file instead of the UR5e's.
  low_level="selfmodel"  scenario B: the same controller, but the gripper's current pose and the IK come
                         from the body model the arm fitted from its own motor babbling
                         (bench/xemb/selfmodel.py), read from XEMB_SELFMODEL_DIR/selfmodel_<arm>.npz.
                         Registered as swm/XembCube-<arm>-selfmodel-v0. The arm keeps the MJCF namespace
"ur5e" so the authors' code finds the gripper ("ur5e/robotiq/...") and the flange site whatever arm
is attached; the arm itself is the one loaded.

Menagerie is read from XEMB_MENAGERIE (default: bench/xemb/menagerie, not in git; ./xemb.sh setup
fetches it at a pinned commit).
"""
import os

import mujoco
import numpy as np
from dm_control import mjcf
from gymnasium.envs.registration import register
from ogbench.manipspace import controllers, mjcf_utils
from stable_worldmodel.envs.ogbench.cube_env import CubeEnv

HERE = os.path.dirname(os.path.abspath(__file__))
MENAGERIE = os.environ.get("XEMB_MENAGERIE", os.path.join(HERE, "menagerie"))
MENAGERIE_COMMIT = "c78175e250ba36b0c131b8886bdce64eb77bb22a"

# Per arm: model file, joint angles to start from (gripper pointing down over the workspace, used as the
# IK seed and for episode resets) and the position servo gains (kp, damping kv, per joint).
# The UR5e entry documents OGBench's values; its code path is OGBench's and does not read it.
# The new arms' gains are set so the gripper follows commands like the UR5e's does (the planner's model
# learned the UR5e's response): random 5-D commands, gripper error after each 0.05 s step against the
# commanded pose, and drift while holding still (bench/xemb/check_tracking.py):
#     ur5e    28.5 mm, 1.3 mm/step      iiwa14  28.9 mm, 1.2 mm/step      panda  28.4 mm, 1.4 mm/step
# With the Menagerie gains (kp 4500/3500/2000, kv = kp / 10) the new arms lagged more: 31.9 and 31.1 mm.
# The iiwa's wrist (last three joints) is softer than its big joints: with a wrist as stiff as the big
# joints, it twisted the cube out of the closing fingers and the scripted expert solved 4 of 15 tasks; with
# this wrist it solves all, and the gripper's path in the 0.1 s after a command stays within 5.4 mm of the
# UR5e's (search over big-joint stiffness, damping and wrist stiffness in bench/xemb/check_tracking.py).
# Base: where each arm is mounted. The camera does not see the base. The iiwa stands 10 cm behind the
# UR5e's spot: at the origin its elbow (at most 120 degrees) cannot fold enough for 12 of the 50 official
# tasks, which put the gripper low and close to the base; 10 cm back it reaches all 50. The Panda keeps
# the origin: its last wrist joint turns about +-166 degrees, so 4 of the 50 gripper rotations are out of
# its reach wherever it stands (bench/xemb/make_tasks.py drops and lists them).
ARMS = {
    "ur5e": dict(xml=None, joints=6, base=(0.0, 0.0, 0.0),
                 home=[-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0],
                 kp=[4500, 4500, 4500, 2000, 2000, 500], kv=[400, 400, 400, 100, 100, 100]),
    "iiwa14": dict(xml=("kuka_iiwa_14", "iiwa14.xml"), joints=7, base=(-0.1, 0.0, 0.0),
                   home=[0.0, 0.5, 0.0, -1.6, 0.0, 1.05, 0.0],
                   kp=[11250, 11250, 8750, 8750, 1000, 1000, 250], kv=[1012.5, 1012.5, 787.5, 787.5, 100, 100, 50]),
    "panda": dict(xml=("franka_emika_panda", "panda_nohand.xml"), joints=7, base=(0.0, 0.0, 0.0),
                  home=[0.0, 0.3, 0.0, -2.2, 0.0, 2.5, 0.785],
                  kp=[9000, 9000, 7000, 7000, 4000, 4000, 1000], kv=[720, 720, 560, 560, 320, 320, 80]),
}


def ik_model(arm):
    """The bare arm, mounted where it stands in the scene, for OGBench's IK (which works in world frame)."""
    spec = mujoco.MjSpec.from_file(arm_xml(arm))
    root = spec.worldbody.first_body()
    root.pos = np.asarray(root.pos) + np.asarray(ARMS[arm]["base"])
    return spec.compile()


def arm_xml(arm):
    path = os.path.join(MENAGERIE, *ARMS[arm]["xml"])
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} missing: run ./xemb.sh setup (or set XEMB_MENAGERIE to a "
                                f"mujoco_menagerie checkout at {MENAGERIE_COMMIT})")
    return path


class XembCubeEnv(CubeEnv):
    """swm's CubeEnv with the arm chosen by `arm`; everything else unchanged."""

    def __init__(self, arm="ur5e", low_level="known", *args, **kwargs):
        if arm not in ARMS:
            raise ValueError(f"arm={arm!r}: one of {sorted(ARMS)}")
        if low_level not in ("known", "selfmodel"):
            raise ValueError(f"low_level={low_level!r}: known or selfmodel")
        self._arm, self._low_level = arm, low_level
        super().__init__(*args, **kwargs)
        if low_level == "selfmodel":
            from bench.xemb.selfmodel import BodyModel
            path = os.path.join(os.environ.get("XEMB_SELFMODEL_DIR", os.path.join(HERE, "selfmodel")),
                                f"selfmodel_{arm}.npz")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path} missing: run ./xemb.sh selfmodel (or set XEMB_SELFMODEL_DIR)")
            self._body = BodyModel.load(path)
        if arm != "ur5e":
            # OGBench builds its IK from the bare UR5e file; do the same with the attached arm's file. During
            # episodes the IK is OGBench's as is: it starts from the current joint angles every step. To place
            # the arm for a task (no current angles to continue from), the 7-joint arms' spare joint is spent
            # pulling toward the home pose, which keeps the joints inside their limits. (Used while acting,
            # that pull swings the arm through its spare motion between steps and can knock the cube.)
            self._home_qpos = np.asarray(ARMS[arm]["home"], dtype=np.float64)
            self._ik_model = ik_model(arm)
            self._ik = controllers.DiffIKController(model=self._ik_model, sites=["attachment_site"])
            self._ik_place = controllers.DiffIKController(model=self._ik_model, sites=["attachment_site"],
                                                          qpos0=self._home_qpos)

    @property
    def arm(self):
        return self._arm

    def build_mjcf_model(self):
        if self._arm == "ur5e":
            return super().build_mjcf_model()
        # ManipSpaceEnv.build_mjcf_model with the arm file swapped; the rest is the same, step by step.
        arena_mjcf = mjcf.from_path((self._desc_dir / "floor_wall.xml").as_posix())
        arena_mjcf.model = "ur5e_arena"
        arena_mjcf.statistic.center = (0.3, 0, 0.15)
        arena_mjcf.statistic.extent = 0.7
        getattr(arena_mjcf.visual, "global").elevation = -20
        getattr(arena_mjcf.visual, "global").azimuth = 180
        arena_mjcf.statistic.meansize = 0.04
        arena_mjcf.visual.map.znear = 0.1
        arena_mjcf.visual.map.zfar = 10.0

        arm_mjcf = mjcf.from_path(arm_xml(self._arm), escape_separators=True)
        arm_mjcf.model = "ur5e"  # namespace the authors' code looks up; the arm is the one loaded above
        for el in list(arm_mjcf.find_all("light")) + list(arm_mjcf.find_all("key")):
            el.remove()

        gripper_mjcf = mjcf.from_path((self._desc_dir / "robotiq_2f85" / "2f85.xml").as_posix(),
                                      escape_separators=True)
        gripper_mjcf.model = "robotiq"
        mjcf_utils.attach(arm_mjcf, gripper_mjcf, "attachment_site")
        mjcf_utils.attach(arena_mjcf, arm_mjcf).pos = ARMS[self._arm]["base"]
        self.add_objects(arena_mjcf)

        self._arm_jnts = mjcf_utils.safe_find_all(arm_mjcf, "joint", exclude_attachments=True)
        self._arm_acts = mjcf_utils.safe_find_all(arm_mjcf, "actuator", exclude_attachments=True)
        self._gripper_jnts = mjcf_utils.safe_find_all(gripper_mjcf, "joint", exclude_attachments=True)
        self._gripper_acts = mjcf_utils.safe_find_all(gripper_mjcf, "actuator", exclude_attachments=True)
        assert len(self._arm_jnts) == ARMS[self._arm]["joints"], [j.name for j in self._arm_jnts]

        if self._ob_type == "pixels":  # the authors' pixel colours for the gripper (their eval uses states)
            arena_mjcf.find("material", "ur5e/robotiq/black").rgba = self._colors["purple"]
            arena_mjcf.find("material", "ur5e/robotiq/pad_gray").rgba = self._colors["purple"]

        mjcf_utils.add_bounding_box_site(
            arena_mjcf.worldbody, lower=np.asarray((*self._target_sampling_bounds[0], 0.02)),
            upper=np.asarray((*self._target_sampling_bounds[1], 0.02)), rgba=(0.6, 0.3, 0.3, 0.2),
            group=4, name="object_bounds")
        mjcf_utils.add_bounding_box_site(
            arena_mjcf.worldbody, lower=np.asarray(self._arm_sampling_bounds[0]),
            upper=np.asarray(self._arm_sampling_bounds[1]), rgba=(0.3, 0.6, 0.3, 0.2),
            group=4, name="arm_bounds")
        return arena_mjcf

    def post_compilation(self):
        if self._arm == "ur5e":
            return super().post_compilation()
        # ManipSpaceEnv.post_compilation with this arm's servo gains instead of the UR5e's six.
        kp = np.asarray(ARMS[self._arm]["kp"], dtype=np.float64)
        kv = np.asarray(ARMS[self._arm]["kv"], dtype=np.float64)
        arm_joint_names = [j.full_identifier for j in self._arm_jnts]
        self._arm_joint_ids = np.asarray([self._model.joint(n).id for n in arm_joint_names])
        self._arm_actuator_ids = np.asarray([self._model.actuator(a.full_identifier).id for a in self._arm_acts])
        self._gripper_actuator_ids = np.asarray(
            [self._model.actuator(a.full_identifier).id for a in self._gripper_acts])
        self._gripper_opening_joint_id = self._model.joint("ur5e/robotiq/right_driver_joint").id
        self._model.actuator_gainprm[self._arm_actuator_ids, 0] = kp
        self._model.actuator_biasprm[self._arm_actuator_ids, 1] = -kp
        self._model.actuator_biasprm[self._arm_actuator_ids, 2] = -kv
        # torque limits stay the arm file's

        from ogbench.manipspace import lie
        self._pinch_site_id = self._model.site("ur5e/robotiq/pinch").id
        self._attach_site_id = self._model.site("ur5e/attachment_site").id
        pinch_pose = lie.SE3.from_rotation_and_translation(
            rotation=lie.SO3.from_matrix(self._data.site_xmat[self._pinch_site_id].reshape(3, 3)),
            translation=self._data.site_xpos[self._pinch_site_id])
        attach_pose = lie.SE3.from_rotation_and_translation(
            rotation=lie.SO3.from_matrix(self._data.site_xmat[self._attach_site_id].reshape(3, 3)),
            translation=self._data.site_xpos[self._attach_site_id])
        self._T_pa = pinch_pose.inverse() @ attach_pose
        self.post_compilation_objects()

    def initialize_arm(self):
        """Start pose for data collection (swm's sampling: a random gripper position from the variation
        space, pointing down, random yaw). The new arms are placed by the limit-aware IK used for tasks."""
        if self._arm == "ur5e":
            return super().initialize_arm()
        from ogbench.manipspace import lie
        pos = np.asarray(self.variation_space["agent"]["ee_start_position"].value, float)
        yaw = self.np_random.uniform(-np.pi, np.pi)
        rot = (lie.SO3.from_z_radians(yaw) @ self._effector_down_rotation).as_matrix()
        self.place_gripper(pos, rot, self._data.qpos[self._gripper_qpos_ids()].copy())

    def set_control(self, action):
        """Scenario A: OGBench's. Scenario B: the same steps with the gripper pose from the fitted body
        model of the joint encoders, and the fitted model's IK (to the pinch point directly)."""
        if self._low_level == "known":
            return super().set_control(action)
        from ogbench.manipspace import lie
        action = self.unnormalize_action(action)
        a_pos, a_ori, a_gripper = action[:3], action[3], action[4]
        q = self._data.qpos[self._arm_joint_ids].copy()  # joint encoders
        T = self._body.fk(q)
        effector_yaw = lie.SO3.from_matrix(T[:3, :3]).compute_yaw_radians()
        gripper_opening = np.clip(self._data.qpos[self._gripper_opening_joint_id] / 0.8, 0, 1)
        target_pos = np.clip(T[:3, 3] + a_pos, *self._workspace_bounds)
        target_ori = (lie.SO3.from_z_radians(a_ori) @ lie.SO3.from_z_radians(effector_yaw)
                      @ self._effector_down_rotation.inverse())
        yaw = np.clip(target_ori.compute_yaw_radians(), -np.pi, np.pi)
        target_rot = (lie.SO3.from_z_radians(yaw) @ self._effector_down_rotation).as_matrix()
        self._data.ctrl[self._arm_actuator_ids] = self._body.ik(target_pos, target_rot, q)
        self._data.ctrl[self._gripper_actuator_ids] = 255.0 * np.clip(gripper_opening + a_gripper, 0.0, 1.0)

    # --- helpers for task rebuilding and checks -------------------------------------------------
    def gripper_pose(self):
        """Pinch point position, yaw (as OGBench reports it) and the gripper's joint angles."""
        from ogbench.manipspace import lie
        pos = self._data.site_xpos[self._pinch_site_id].copy()
        yaw = lie.SO3.from_matrix(self._data.site_xmat[self._pinch_site_id].reshape(3, 3)).compute_yaw_radians()
        gripper_q = self._data.qpos[self._gripper_qpos_ids()].copy()
        return pos, float(yaw), gripper_q

    def gripper_rotation(self):
        """Full orientation of the pinch frame (3x3). The gripper sags a few degrees from vertical under
        gravity, so copying the full orientation, not only the yaw, reproduces a state faithfully."""
        return self._data.site_xmat[self._pinch_site_id].reshape(3, 3).copy()

    def joints_within_limits(self, q, tol=1e-6):
        rng = self._model.jnt_range[self._arm_joint_ids]
        lim = self._model.jnt_limited[self._arm_joint_ids].astype(bool)
        return bool(np.all(~lim | ((q >= rng[:, 0] - tol) & (q <= rng[:, 1] + tol))))

    def _gripper_qpos_ids(self):
        return np.asarray([self._model.jnt_qposadr[self._model.joint(j.full_identifier).id]
                           for j in self._gripper_jnts])

    def _gripper_qvel_ids(self):
        return np.asarray([self._model.jnt_dofadr[self._model.joint(j.full_identifier).id]
                           for j in self._gripper_jnts])

    def cube_qpos_ids(self):
        jid = self._model.joint("object_joint_0").id if _has_joint(self._model, "object_joint_0") else None
        if jid is None:  # the cube's free joint, whatever its name
            jid = [i for i in range(self._model.njnt) if self._model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE][0]
        a, v = self._model.jnt_qposadr[jid], self._model.jnt_dofadr[jid]
        return np.arange(a, a + 7), np.arange(v, v + 6)

    def place_gripper(self, pos, rot, gripper_q, seed_qpos=None, iters=300, tries=12):
        """Put this arm's pinch point at `pos` with orientation `rot` (3x3) and the gripper's own joints at
        `gripper_q`, within the arm's joint limits. IK starts from `seed_qpos` (or home); if that ends
        outside a limit or short of the pose, it restarts from the home pose and from random joint angles
        within the limits (fixed seed), and keeps the closest valid solution.
        Returns (position error in m, orientation error in rad, joint angles)."""
        from ogbench.manipspace import lie
        pos = np.asarray(pos, np.float64)
        T_wa = lie.SE3.from_rotation_and_translation(lie.SO3.from_matrix(np.asarray(rot)), pos) @ self._T_pa
        lo, hi = self._model.jnt_range[self._arm_joint_ids].T
        rng = np.random.default_rng(0)
        seeds = [self._home_qpos if seed_qpos is None else np.asarray(seed_qpos, np.float64), self._home_qpos]
        seeds += [rng.uniform(0.8 * lo, 0.8 * hi) for _ in range(tries)]
        best = None
        for seed in seeds:
            ik = getattr(self, "_ik_place", self._ik)  # the UR5e: OGBench's IK
            q = ik.solve(pos=T_wa.translation(), quat=T_wa.rotation().wxyz, curr_qpos=np.asarray(seed, np.float64),
                         max_iters=iters, pos_thresh=1e-5, ori_thresh=1e-4)
            pe, re = self._set_arm(q, gripper_q, pos, rot)
            valid = self.joints_within_limits(q)
            key = (not valid, pe + 0.05 * re)
            if best is None or key < best[0]:
                best = (key, q, pe, re)
            if valid and pe < 1e-4 and re < 1e-3:
                break
        _, q, pe, re = best
        self._set_arm(q, gripper_q, pos, rot)
        return pe, re, q

    def _set_arm(self, q, gripper_q, pos, rot):
        self._data.qpos[self._arm_joint_ids] = q
        self._data.qvel[:] = 0
        self._data.qpos[self._gripper_qpos_ids()] = gripper_q
        self._data.ctrl[self._arm_actuator_ids] = q
        mujoco.mj_forward(self._model, self._data)
        got_pos, got_rot = self._data.site_xpos[self._pinch_site_id], self.gripper_rotation()
        cos = np.clip((np.trace(got_rot.T @ np.asarray(rot)) - 1) / 2, -1, 1)
        return float(np.linalg.norm(got_pos - pos)), float(np.arccos(cos))


def _has_joint(model, name):
    try:
        model.joint(name)
        return True
    except KeyError:
        return False


for _arm in ARMS:
    register(id=f"swm/XembCube-{_arm}-v0", entry_point="bench.xemb.env:XembCubeEnv", kwargs={"arm": _arm})
    register(id=f"swm/XembCube-{_arm}-selfmodel-v0", entry_point="bench.xemb.env:XembCubeEnv",
             kwargs={"arm": _arm, "low_level": "selfmodel"})
