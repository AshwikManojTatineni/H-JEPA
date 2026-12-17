# Cross-embodiment: frozen H-JEPA planner on arms it was never trained on

Status: design. Phase A is implemented in `bench/xemb/`; phases B and C are planned.
Code: `bench/xemb/` (environment, tasks, low-level controllers), `xemb.sh` and `bench/xemb.slurm` (jobs).

## 1. Question

Can a planner trained only on one arm control other arms with no retraining and no fine-tuning,
if a separate low-level layer handles the new body?

The planner is H-JEPA (and LeWM, its flat baseline) with the authors' released OGBench Cube weights,
trained on a simulated UR5e. π0.5 fine-tuned on the same UR5e data (`./vla.sh`, exp `small`) runs as
the VLA reference under the same conditions.

## 2. What the paper did, and what is new here

- The paper's manipulation results are OGBench Cube: a simulated UR5e with a Robotiq 2F-85 gripper
  (the paper says only "a robot arm"), trained on 9,800 scripted-expert episodes, tested closed loop
  on 50 tasks (goal 20 steps ahead, 30 steps allowed).
- DROID (real Franka video) is scored offline only; no robot is controlled.
- Nothing in the paper, or in V-JEPA 2, PLDM or Sensorimotor World Models, moves a trained model to a
  different arm, or uses motor babbling. V-JEPA 2-AC ran unchanged on Franka arms in new labs: same arm,
  new place. This experiment is new.

## 3. Two levels, kept separate

```
front camera (224×224)
   │
   ├──► H-JEPA planner (released UR5e Cube weights, frozen, unchanged)
   │        5-D command every 0.05 s: move the gripper by dx, dy, dz (≤ 5 cm), rotate it by dyaw
   │        (≤ 0.3 rad), open/close it (±1). Replans from a new image every 0.5 s.
   │
   └──► gripper tracker (phases B and C) ──► gripper position, yaw, opening
                                                   │
            ┌──────────────────────────────────────┘
            ▼
   low-level layer (the only thing that changes between scenarios)
            │  turns the 5-D command into joint targets for whichever arm is attached
            ▼
   joint position servos of the arm (MuJoCo)
```

The planner never sees joints, the cube's position or anything but the camera image. The low-level
layer never sees the planner's internals, only the 5-D command it sends. This is the interface the
planner was trained with, so it runs exactly as in the paper.

In OGBench the low-level layer is `ManipSpaceEnv.set_control`: scale the command, add it to the
current gripper pose (clipped to the workspace box, gripper pointing down, only yaw free), solve
differential IK for the UR5e flange, and send the joint angles to the PD servos.

## 4. Scene

OGBench Cube (`swm/OGBCube-v0`, single cube) exactly as the authors evaluate it: same table, floor,
lighting, cube, the `front_pixels` camera at 224×224, `ob_type: states` (arm drawn opaque), 25 physics
steps of 2 ms per command. Only the arm changes:

| Arm | Role | Joints | Source |
|---|---|---|---|
| UR5e | baseline, the arm the models were trained on | 6 | OGBench's own description |
| KUKA iiwa 14 | cross-embodiment target | 7 | MuJoCo Menagerie `kuka_iiwa_14` |
| Franka Panda | cross-embodiment target | 7 | MuJoCo Menagerie `franka_emika_panda` (no hand) |

- Every arm carries the same Robotiq 2F-85 gripper on its flange, with the authors' gripper colours.
  The UR5e and the Panda stand at the world origin; the iiwa stands 10 cm further back, because at the
  origin its elbow (at most 120°) cannot fold enough for 12 of the 50 official tasks, which put the
  gripper low and close to the base. The camera does not see the bases.
- Each new arm's servo gains are set so its gripper follows the 5-D commands like the UR5e's does (the
  planner learned the UR5e's response, including its lag): see section 9. The iiwa's wrist is softer
  than its big joints; with a wrist as stiff as the big joints it twisted the cube out of the closing
  fingers.
- From `front_pixels` the image shows mostly the gripper, the cube and the table; of the arm, only the
  wrist at the top edge is in view. With the gripper kept identical, the visual change is that strip.
- Menagerie is fetched at a pinned commit by the setup job (not stored in the repository).

## 5. Low-level scenarios

All three run under the same frozen planner, scene and tasks.

| | Low-level layer | Knows the arm's model file? | Gripper feedback | Training |
|---|---|---|---|---|
| **A. Known kinematics** | OGBench's controller with the arm's own IK (differential IK on the Menagerie model) | yes | forward kinematics (exact) | none |
| **B. Motor babbling** | IK through a body model fitted from random joint motions | no | gripper tracker on the front camera | minutes per arm |
| **C. Teacher–student** | one recurrent policy for any arm, adapting from recent motion (RAPTOR-style) | no | gripper tracker on the front camera | teachers + distillation on randomized arms; never on the test arms |

### A. Known kinematics (implemented)

The OGBench controller, unchanged except that its IK solves for the attached arm. This is the
reference: the best a body model can do, so any drop relative to the UR5e comes from vision or from
the arm's own physics (link collisions, servo response), not from the body model.

### B. Motor babbling self-model (planned)

1. The arm makes random smooth joint motions (babbling in joint space, the arm's own motors) in an
   empty scene.
2. The gripper tracker (section 6) reads the gripper pose from the front camera at every step.
3. A kinematic model (link offsets and joint axes of a serial chain, from the joint angles to the
   tracked gripper pose) is fitted by least squares.
4. The low-level layer is OGBench's controller with forward and inverse kinematics from that fitted
   model instead of the model file. Its error against A is the cost of not knowing the body.

### C. Teacher–student universal controller (planned)

Following RAPTOR (arXiv 2509.11481), which flies 10 different real quadrotors with one ~2k-parameter
recurrent policy distilled from 1,000 RL teachers, adapting in context without fine-tuning. RAPTOR
covers quadrotors only (fixed 4-motor layout, pose from motion capture); arms with 6–8 joints and a
variable joint count are an extension.

- **Randomized arms:** serial chains with 6–8 revolute joints (6 is the minimum for a free gripper
  pose with the gripper pointing down), random link lengths, joint axes and masses, servo gains, and a
  per-joint health factor in [0, 1] that can drop mid-episode. Each carries the Robotiq gripper and must
  reach the Cube workspace.
- **Teachers:** one RL policy per sampled arm. Input: the 5-D command, joint angles, velocities,
  torques, previous action, the true gripper pose and the arm's true parameters. Output: joint target
  changes. Reward: the gripper reaches the commanded pose within the 0.05 s step. No images, so many
  arms train in parallel on GPU.
- **Student:** one policy for all arms, distilled from the teachers (DAgger-style on-policy data).
  Per-joint encoder shared across joints, a shared per-joint GRU (works out the body from recent
  motion), one transformer layer across joints and the command with a joint-position-in-chain
  embedding (an arm is an ordered chain), and a shared per-joint output head. Input: the 5-D command,
  per-joint readings and the tracker's gripper estimate; no model file. An auxiliary readout of the
  joint health factor checks that the hidden state carries body information.
- **Feedback during distillation:** the tracker's estimate is imitated as the true pose plus noise and
  delay matched to the tracker's measured error; the real tracker is used at evaluation.
- **Deployment:** hidden state starts at zero; the student runs on the iiwa and Franka it never saw.

## 6. Gripper tracker (phases B and C)

The same front camera the planner uses, no extra sensor and no marker (a marker would change the
images the frozen planner sees). A small CNN maps the 224×224 frame to the gripper's position, yaw,
opening and a confidence. Because the gripper is the same Robotiq on every arm, it only has to
recognise the gripper. Trained on renders of randomized arms (section 5C) with the true pose as the
label; its error on the iiwa and Franka, which it never saw, is reported before it is used. Depth comes
from the gripper's known size in the image; when the arm hides the gripper the confidence drops and
the controller relies on joint motion.

## 7. Tasks

Both Cube task sets already run on the UR5e:

| Set | Tasks | Goal | Steps allowed |
|---|---|---|---|
| Official Cube (`goal_offset_20_pickup_val.pt`) | 50 | frame 20 steps later in held-out expert data | 30 |
| Cube pose benchmark (`cube_pose_v1`) | 150 (near / mid / far) | fixed cube pose, hand hovering | 100 |

A task stores UR5e joint angles and goal images showing the UR5e, so each is rebuilt per arm
(`bench/xemb/make_tasks.py`):

- **Start:** the same cube pose and velocity, and the same gripper position, full orientation (it sags
  a few degrees under gravity) and opening; the arm's joint angles come from IK on that arm within its
  joint limits, and its joint velocities move the gripper as it moved (the gripper's own joints are
  copied). Tasks whose start or goal pose the arm cannot reach within its joint limits (5 mm, 3°) are
  reported and dropped: the Panda's last wrist joint turns about ±166°, so 4 of the 50 official gripper
  rotations are out of its reach. Results are compared on the tasks every arm can do (46 of the 50
  official tasks), and also given per arm on all of its tasks.
- **Goal image:** rendered with that arm at the goal's gripper pose and cube pose, so the goal shows
  the robot being controlled.
- **Success:** unchanged, the environment's own test.
- The UR5e is rebuilt by the same code, as a check that rebuilding changes nothing.

## 8. Methods per arm

1. LeWM, flat planner (released weights, seed 42; 43 and 44 optional)
2. H-JEPA, 3 levels (released weights, same seeds), the authors' `cube_l3` planner
3. π0.5 fine-tuned on Cube (exp `small`)
4. Scripted expert with the true poses, through the same 5-D command (OGBench's Cube oracle): shows
   each task is solvable on that arm through that low-level layer
5. Random actions (floor)

## 9. Checks before reading the results

Results of the local checks (Windows, CPU) are given after each item; the Torch jobs repeat them.

1. **UR5e through the new code** reproduces the authors' environment, and its rebuilt goal images
   match the originals. Local: from the same state and commands, the arm-swapped env with the UR5e
   renders exactly the authors' images (largest pixel difference 0). Rebuilt UR5e goal images differ
   from the stored ones by 1.37 on average (0–255), against 1.42 for re-rendering the stored states
   directly: the stored images were drawn with slightly different rendering, and the rebuild adds
   nothing to that.
2. **The scripted expert** succeeds on the iiwa and Franka about as often as on the UR5e. If it does
   not, that arm cannot do the tasks with this low-level layer and the planner's score means nothing.
   Local, official tasks (30 steps): UR5e 50/50, iiwa 49/50, Panda 46/46; a small pose set (9 tasks,
   100 steps): iiwa and Panda 9/9.
   **Response to commands** (`bench/xemb/check_tracking.py`, random 5-D commands): gripper error after
   each step against the commanded pose, and drift while holding still:

   | Arm | Tracking | Holding drift |
   |---|---|---|
   | UR5e | 28.5 mm | 1.3 mm/step |
   | iiwa 14 | 27.9 mm | 1.1 mm/step |
   | Panda | 28.4 mm | 1.2 mm/step |

   With the Menagerie gains the new arms lagged more (31.9 and 31.1 mm); with an iiwa wrist as stiff as
   its big joints the expert solved 4 of 15 tasks.
3. **Where a drop comes from:** for the same scene, how far H-JEPA's level-1 latent moves when only the
   arm is swapped (`bench/xemb/latent_shift.py`, `./xemb.sh shift`), against how far it moves for a 1 cm cube
   shift. A large arm-swap shift points at vision; a small one with a failing planner points at the
   arm's physics.
4. For B and C: the tracker's error on unseen arms, and the expert's success through each layer.

## 10. Compute

No model is trained in phase A.

| Job | Resources | Expected |
|---|---|---|
| `./xemb.sh setup` | CPU | minutes: fetch Menagerie |
| `./xemb.sh tasks` | CPU (software rendering) | under 1 h: rebuild both task sets for 3 arms, previews |
| `./xemb.sh refs` | CPU | 1–2 h: scripted expert and random, 3 arms × 2 sets |
| `./xemb.sh jepa <arm>` | GPU, one job per arm | 2–3 h: LeWM and H-JEPA on both sets, 4 videos each |
| `./xemb.sh pi05 <arm>` | GPU, one job per arm | 1–3 h: π0.5 server and both sets |

Phase C's teacher training is GPU-heavy (many arms in parallel, no rendering) and is sized when phase A
results are in.

## 11. Phases

| Phase | Content | Status |
|---|---|---|
| A | arm-swappable Cube scene, scenario A, task rebuilding, jobs | done; results in section 12 |
| Latent shift | does the frozen encoder see the arm? | done; results in section 12 |
| Round 2 | H-JEPA fine-tuned on the Franka; B with a babbled body model | implemented (section 13); Torch runs pending |
| Gripper tracker | camera gripper estimate replacing B's noisy true-pose sensor | planned, with C |
| C | randomized arms, teachers, student | after round 2 |
| Frozen foundation encoder (Path A) | H-JEPA's levels on a frozen DINOv2 / SigLIP 2 encoder instead of its own ViT-Tiny; first a latent-shift pre-screen of both encoders (no training), then a full UR5e retrain if it passes | after C |

## 12. Round 1 results (seed 42, official Cube tasks, success %)

| | UR5e | iiwa 14 | Franka |
|---|---|---|---|
| Scripted expert (A) | 100 | 98 | 100 |
| H-JEPA 3-level, released | 50 | 0 | 2 |
| LeWM, released | 20 | 0 | 4 |
| π0.5 fine-tuned on UR5e Cube | 0 | 2 | 13 |

The control path works on every arm; the frozen planners do not transfer. The latent-shift check
(`logs/xemb/latent_shift.md`) shows the Franka moves H-JEPA's latent as much as a 4 cm cube move, the
iiwa about as much as a 1 cm move, and LeWM's latent hardly at all, yet LeWM also fails: one arm in the
training data leaves both the encoder's response to a new arm and the predictor's model of how
commands move the image untested.

## 13. Round 2: fine-tuning on one new arm, and a babbled body model

Question: does H-JEPA recover on a new arm after seeing that arm's data, as π0.5 does after fine-tuning,
and does it matter whether the low-level layer knows the arm's model file?

**Fine-tune (Franka).** `bench/xemb/collect.py` records OGBench's scripted Cube expert (the policy behind
the paper's Cube data, with its per-episode action noise) through the Franka in the same scene, scenario A
low level: 2,000 training and 100 validation episodes of 200 steps, in the LeWM Cube file layout.
`bench/xemb/finetune.py` runs the authors' `main_hjepa.py` with
`bench/xemb/config/train/cube_hjepa_l3_ft_panda.yaml` (their `cube_hjepa_l3` with the Franka data, the
Franka's 30-number state layout and 4 epochs), after loading the released UR5e weights into the model it
builds. Output: `ckpts/cube/cube_hjepa_l3_ft_panda/seed42/`, the same layout as the released models.

**B: babbled body model.** `bench/xemb/selfmodel.py`. Each arm moves its own joints, first one at a
time, then 500 random poses, and its gripper pose is measured. In this round the sensor is the
simulator's true pose plus noise (1 mm, 0.3°), standing in for the camera gripper tracker. A
product-of-exponentials chain (one screw axis per encoder) is fitted: each axis starts from its own
one-joint wiggles, then all are refined together by least squares. The low-level layer is OGBench's
controller with the gripper's current pose and the IK from this model (`low_level="selfmodel"` in
`env.py`); nothing reads the arm's model file. Local checks on the Franka: held-out gripper error 0.34 mm
and 0.08° from 190 babbled poses; tracking 28.1 mm through the body model against 28.3 mm with the model
file; scripted expert 20 of 20 official tasks either way. UR5e: 0.33 mm.

**Evaluation matrix** (`./xemb.sh round2`): released and fine-tuned H-JEPA × {A, B} × {UR5e, iiwa, Franka}
× {official, pose}. The UR5e column shows how much the fine-tune forgets its original arm; the iiwa column
shows whether what it learned on the Franka carries to an arm it has still never seen. The scripted
expert also runs through B on every arm.

**Not tested locally** (no room on this PC's drives): the full data collection (only a one-episode run),
loading the released weights inside `main_hjepa.py`, and the training itself. `FT_SMOKE=1 ./xemb.sh
finetune` runs 20 training steps on Torch to check these before the full run.

Not in this round: fine-tuning π0.5 on the Franka (the matching VLA comparison), and phase C.

## 14. Replaced work

The earlier plan trained H-JEPA and LeWM from scratch on iiwa pushing babbling (`bench/iiwa/`,
`iiwa.sh`). It answered a different question (can each method learn a new robot from cheap data) and is
removed; it remains in git history at commit `5eb1479`. The CPU rendering setup from that work
(`bench/cpu_gl.sh`) is kept.
