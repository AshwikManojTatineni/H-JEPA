# Cube pose benchmark

One set of start → goal cube poses on the OGBench Cube robot (UR5e arm with a Robotiq gripper, in
MuJoCo). Every method is scored on it the same way: world-model planning, VLAs, an agent, and RL.
The methods differ, but each one sees the same tasks, the same goal image, the same step budget and
the same success test.

## Tasks (`make_tasks.py`)

- **150 tasks, 50 per band.** The bands are set by how far the cube must travel on the table:
  - **near:** 6–10 cm (the official H-JEPA tasks are mostly this short)
  - **mid:** 10–20 cm
  - **far:** 20–35 cm
- **Start and goal rotations** are each drawn independently from ±45°. The cube looks the same
  every 90°, so the rotation change is recorded and results can also be split by it.
- **Start state:** the cube at its start pose. The arm starts in a random but seeded ready pose
  above the table, with the gripper open.
- **Goal image:** the cube at its goal pose with the arm hovering 10 cm above it. The arm pose is
  fixed so that methods which compare whole images, such as H-JEPA, are not penalised by a random
  arm in the goal.
- **Physically consistent states:** both states are set with the environment's own inverse
  kinematics and then settled with a few hold-still steps. They are not edited images.
- **File format:** the authors' `dataset_eval_trajs_v1`, so their `eval.py` runs H-JEPA and LeWM on
  it unchanged. A `.json` file next to it lists each task's band, distance and rotation change.
- **Success:** the environment's own test, the cube within 4 cm of the goal position.
- **Budget:** 100 steps per task. The scripted expert needs 31–49 steps, even on far tasks.

## Methods

The plan for comparing different kinds of policy. Every learned method trains on the same data, the
Cube training split that H-JEPA used, with goals relabelled from later frames of the same episode.

| Method | What it is | Training | Status |
|---|---|---|---|
| Scripted expert | OGBench's data-collection policy; reads the true poses | none (upper reference) | ready: `./bench.sh oracle` |
| Random actions | uniform actions | none (floor) | ready: `./bench.sh random` |
| LeWM, H-JEPA 3-level | authors' released checkpoints, gradient planning | none (already trained on this data) | ready: `./bench.sh jepa` |
| π0.5 (openpi) | general-purpose VLA, goal image as a second camera | fine-tune on Cube | ready: `./vla.sh` (below) |
| ABot-M0 | ABot's arm VLA (amap-cvlab/ABot-Manipulation) | fine-tune on Cube | to do |
| ABot-AgentOS-style agent | Qwen3-VL planner + ABot-M0 skill + image-based verifier with retries | uses the fine-tuned ABot-M0 | to do |
| HIQL / GCIQL | offline goal-conditioned RL from pixels (OGBench) | train on Cube | to do |
| ABot-M0 + PPO | RL fine-tuning of the VLA in this simulator (RLinf) | PPO from the fine-tuned ABot-M0 | to do |

New methods plug into `harness.py`. A policy is a class with `reset(task_meta)` and `act(obs)`,
which returns the environment's 5-number action. Run it with
`./bench.sh rollout package.module:Class name`.

## Running on Torch

The benchmark needs the authors' environment and the Cube checkpoints from
`./official.sh install cube`.

| Command | What it does | Job | Time (estimate) |
|---|---|---|---|
| `./bench.sh tasks` | generate the 150 tasks and a preview image | GPU | ~10 min |
| `./bench.sh oracle` | scripted expert on all tasks | GPU | ~15 min |
| `./bench.sh random` | random actions on all tasks | GPU | ~30 min |
| `./bench.sh jepa` | LeWM and H-JEPA 3-level, seeds 42/43/44, plus 4 videos per model for seed 42 | 3 GPU jobs | ~2–6 h each |
| `./bench.sh summary` | table per method and band, written to `logs/bench/summary.md` | login node | seconds |

Every benchmark job gets a GPU, even the short ones: MuJoCo renders through EGL, which comes with
the GPU driver. `AFTER=<job id>` queues a job behind another one, for example the task generation.

Outputs:
- Results: `/scratch/$USER/hjepa_work/bench/results/cube_pose_v1/<method>/`.
- Rollout videos (scripted expert, random and any harness policy):
  `logs/bench/videos/<method>/task_<i>_<success|fail>.mp4`, camera view on the left and the goal on the right.
- H-JEPA and LeWM videos: `logs/bench/videos/cube_pose_<model>_s42/task_<i>_<success|fail>.mp4`.

## π0.5 (openpi)

π0.5 runs through [openpi](https://github.com/Physical-Intelligence/openpi) (Apache-2.0), pinned at
commit `215abfb`, in its own environment. The benchmark harness runs in the authors' environment
and queries the model through openpi's websocket policy server, which is how openpi runs its own
LIBERO evaluation.

**Data** (`convert_lerobot.py`):
- **Source:** the same 9,800 training episodes H-JEPA used, from LeWM's `cube_single_expert.h5`
  (10,000 episodes of 200 steps). The 200 validation episodes are never read.
- **One training episode per move:** each episode is a series of moves by the scripted expert, and
  `privileged_target_block_pos` says where the cube is going. Each move becomes one LeRobot episode.
- **Goal image:** the first frame where the cube rests within 4 cm of the target, the gripper has
  opened and the hand has lifted 6 cm or more. That matches the benchmark's goal images.
- **What is kept:** the move's frames before the goal frame, each with the camera image, the goal
  image, the state, the executed 5-D action and one fixed prompt. The expert's retreat after
  placing is dropped, as are moves that never reach their target.
- **State:** end-effector position, yaw and gripper closure, the usual VLA proprioception. It does
  not include the cube or goal pose. H-JEPA plans from images alone.

**Model** (`vla/pi05_cube.py`):
- **Starting point:** openpi's `pi05_libero` recipe, initialised from the π0.5 base weights.
- **Inputs:** the camera image goes in the base-camera slot, the goal image in the wrist slot, and
  the third slot is masked.
- **Actions:** chunks of 10 actions; the first 5 are executed before asking again.
- **Training:** 20,000 steps at batch size 64, cosine learning rate with a 5e-5 peak, and EMA of
  the weights.

| Command | What it does | Job | Time (estimate) |
|---|---|---|---|
| `./vla.sh setup` | openpi env, Cube training data (46 GB download, unpacked; archive deleted after), π0.5 base weights | CPU | 3–5 h |
| `./vla.sh convert` | LeRobot dataset (~55 GB) and normalisation stats; report in `logs/bench/lerobot_report.json` | CPU | 6–12 h |
| `./vla.sh smoke` | the whole pipeline with openpi's tiny dummy model: 50 training steps, then serving and 3 tasks | GPU | ~15 min |
| `./vla.sh train [exp]` | full fine-tune (more than 70 GB of GPU memory; H200 by default, `GPU=...` to change; 128 GB of RAM, `TRAIN_MEM=...`: each checkpoint save copies about 50 GB into RAM, and the first save needed just over 96 GB) | GPU | ~2.5 s per step at batch 64 on an H200 (about 7 h for 10k steps), resumes after requeue |
| `./vla.sh eval [exp] [step]` | serve the latest (or given) checkpoint and run all 150 tasks plus 4 videos | GPU | ~1–3 h |

`./vla.sh all` queues all five jobs, each starting when the previous one succeeds. `EPISODES=2000`
converts fewer episodes for a faster first run. Results go into the same table as the other methods
(`./bench.sh summary`); videos go to `logs/bench/videos/pi05_<exp>/`.
