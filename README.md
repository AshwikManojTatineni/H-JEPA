# H-JEPA: hierarchical JEPA world models for visual planning, on Torch

A PyTorch reimplementation of *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual
Planning* (Zhang, Terver, Rabbat, LeCun, Balestriero; arXiv:2610.06805), set up to run on NYU's Torch
cluster the same way as `ncr_robot`: an NGC container converted to a SIF on scratch, `install.sh`
for one-time setup, and `train.sh` submitting chained Slurm jobs (train and evaluate, then a
CPU job for the tables and figures).

## What the paper does

H-JEPA stacks action-conditioned JEPA world models. Level 1 encodes frames (LeWM: a ViT-Tiny with
a [CLS] projector); each higher level encodes every second state of the level below with a small
MLP, pools the intervening action embeddings into a 4-D macro-action, and predicts its own next
state. Every level is trained on a JEPA prediction loss plus SIGReg, which keeps the embeddings
Gaussian so they cannot collapse. All levels train together, end to end. Planning runs top-down:
the top level plans to the goal, and its predictions become subgoals for the level below, down to
primitive actions. On Visual AntMaze a three-level hierarchy raises success from 18% to 73%.

## Repository structure

```
hjepa/
├── sigreg.py           # SIGReg (Epps-Pulley on random projections), synchronised across GPUs (§K.3)
├── models.py           # ViT encoder, adaLN causal predictor, macro-action pooling, IDM head
├── hierarchy.py        # the H-JEPA stack: clip layout (Table 3), per-level losses, HWM variant
├── planner.py          # top-down gradient planning, horizon schedule, commit/replan loop (§2.2, §E)
├── probe.py            # per-level MLP probes, NMSE (§3, §D)
├── data.py             # episodic .npy sources and the clip sampler
├── config.py           # loads configs/<env>.yaml; variants lewm / hjepa / hwm
└── envs/
    ├── fourroom.py     # FourRoomDistractors, rebuilt from §B (vectorised sim + GPU renderer)
    └── ogbench_envs.py # Visual AntMaze and OGBench Cube: dataset conversion, tasks, planning env
configs/                # fourroom.yaml, antmaze.yaml, cube.yaml (Tables 4 and 7)
scripts/
├── prepare_data.py     # collect FourRoom data / download and convert OGBench data
├── train.py            # training (single GPU or torchrun), resumes from last.pt
├── evaluate.py         # planning success, cost-space ablation (Table 1), probes
└── report.py           # summary.md + figures for one results folder
install.sh / install.slurm   # one-time setup (CPU job)
train.sh / train.slurm       # GPU jobs: smoke, train, eval, full depth comparison
post.slurm                   # CPU job: tables and figures
tests/                       # unit tests (pytest)
```

## Quick start on Torch

```bash
ssh <netid>@login.torch.hpc.nyu.edu
cd ~/H-JEPA                  # this folder, cloned or copied to Torch
./install.sh                 # once: PyTorch container + venv + FourRoom data to /scratch/$USER/hjepa_work
./install.sh antmaze cube    # also download and convert the OGBench datasets (tens of GB)
./train.sh smoke             # ~2 min: a tiny 2-level run, 3 planning tasks and a small probe
./train.sh fourroom          # the depth comparison: LeWM, H-JEPA 2-4 levels, HWM 2-4 levels, 3 seeds
./train.sh antmaze           # the same for Visual AntMaze (and ./train.sh cube)
```

`./train.sh <env>` submits one GPU job per model and seed (7 models x 3 seeds = 21). Each job trains,
then evaluates the run (planning on 50 tasks, the cost-space ablation, probes). A CPU job writes the
tables and figures once every GPU job has finished. Everything lands in one folder:

```
logs/results/<date>_<env>/
├── summary.md              # success per model and depth, Table 1 ablation, probe NMSE, final losses
├── success_vs_depth.png    # Fig. 6 (bottom)
├── probe_nmse.png          # Fig. 4
├── training_curves.png     # Fig. 10
└── runs/<model>_L<levels>_s<seed>/
    ├── config.json, train.jsonl, final.pt, last.pt
    ├── plan_final.json     # per-task success, steps, replans, time
    ├── ablation.json       # flat level-1 planning with the goal cost in each level's space
    └── probe.json          # NMSE per entity and level
```

Copy it to your laptop with `scp -r <netid>@login.torch.hpc.nyu.edu:H-JEPA/logs/results/<folder> .`

Smaller runs: `MODELS="lewm:1 hjepa:2 hjepa:3" SEEDS=42 ./train.sh fourroom` is 3 GPU jobs and the
report. One run alone: `./train.sh train fourroom hjepa 3 42` (submitting it again resumes from its
`last.pt`; `EVAL=0` skips the evaluation). To evaluate a run again:
`./train.sh eval logs/runs/fourroom_hjepa_L3_s42`. Multi-GPU: `GPUS=4 ./train.sh train ...`
runs `torchrun` on 4 GPUs; SIGReg all-reduces its characteristic functions, so the loss is the same
however the batch is split (the paper's Table 11; checked in `tests/`).

## The authors' released checkpoints

Everything above trains this reimplementation from scratch. The authors also published their code
([kevinghst/H-JEPA](https://github.com/kevinghst/H-JEPA)) and 84 trained checkpoints
([jepa-world-models/h-jepa](https://huggingface.co/jepa-world-models/h-jepa)), both MIT. Their
checkpoints do not load into this code (different modules and file format), so `official.sh` runs
their own `eval.py` on their weights instead, inside the same container:

```bash
./official.sh install fourroom           # once, CPU: their code (pinned), Python 3.11 + torch 2.7.1, weights, tasks
./official.sh install fourroom ant cube  # or several environments at once
./official.sh eval fourroom              # one GPU job per seed (42, 43, 44): all 7 models, Figure 6
./official.sh summary                    # mean ± SE of what has finished, next to the paper's numbers
./official.sh video fourroom 4           # one GPU job: the first 4 tasks as videos (LeWM and H-JEPA 3)
```

`official.sh video` runs their `eval.py` unchanged on a few tasks and saves what the simulator renders
(the MuJoCo ant or arm for `antmaze` and `cube`) beside the goal image, one
`logs/official/videos/<env>_<model>_s<seed>/task_<i>_<success|fail>.mp4` per task. `MODELS` and
`SEEDS` pick other checkpoints; its planning results go to a scratch `eval_video_*` folder, so the
tables are not affected.

`SEEDS=42` evaluates one seed; `MODELS="lewm hjepa_l3"` a subset; `LADDER=1` adds the cost ladder
(Tables 1 and 9). AntMaze evals are long (up to about 4 h each), so it gets one job per model and
seed. A finished eval is skipped and an interrupted one resumes, so resubmitting is safe. Results stay
beside each checkpoint in `/scratch/$USER/hjepa_work/official/home/ckpts/<env>/<env>_<model>/seed<seed>/eval_<planner>/metrics.yaml`,
and every job rewrites `logs/official/summary.md`. Their FourRoom tasks and data generator differ
from the ones in `hjepa/envs/fourroom.py`, so compare each codebase with the paper, not with each other.

## Cube pose benchmark

`./bench.sh` places the cube at chosen start and goal poses across the table: 150 tasks in three
distance bands. It scores every method on the same tasks with the same success test: the released
H-JEPA and LeWM checkpoints, a scripted expert, and, as they are added, fine-tuned VLAs (π0.5,
ABot-M0), an ABot-AgentOS-style agent and offline RL. π0.5 is fine-tuned and scored with `./vla.sh`. See [bench/README.md](bench/README.md).

## Cluster resources

| Job | Request |
| --- | --- |
| `install.sh` | CPU only: 10 cores, 64 GB RAM, 4 h cap |
| `train.sh smoke` | 1 GPU (any type), 10 cores, 64 GB RAM, 1 h cap |
| training + evaluation | 1 GPU (any type), 10 cores, 64 GB RAM; cap 12 h FourRoom, 24 h AntMaze, 8 h Cube (`TRAIN_TIME`) |
| `train.sh eval` alone | 1 GPU (any type), 10 cores, 64 GB RAM, 12 h cap (`EVAL_TIME`) |
| report | CPU only: 4 cores, 16 GB RAM, 30 min |
| `official.sh install` | CPU only: 8 cores, 32 GB RAM, 3 h cap |
| `official.sh eval` | 1 GPU (any type), 10 cores, 64 GB RAM; cap from the authors' per-eval limits (about 9 h FourRoom, 5 h Cube, 4.5 h per AntMaze model) |

Account `torch_pr_742_tandon_advanced`, as in `ncr_robot`. Each GPU job logs utilisation to
`logs/gpu_<job>.csv` and prints its mean at the end. Planning runs many small sequential kernels, so
the evaluation part of each job keeps the GPU less busy than training; if Torch flags it for low
utilisation, raise the planner's sample counts.

## What matches the paper, and what differs

Implemented as described: the hierarchy and clip layout (stride 2, window 1, 4 top-level states,
3-state causal context, Table 3), ViT-Tiny + BatchNorm projector, adaLN causal predictors, MLP upper
encoders, one-layer macro-action pooling to 4-D, SIGReg with 1024 projections on (T, N, D), the
optimiser (AdamW, 1e-3 decay, 1% warm-up, cosine, clip 1.0, bf16, lr 5e-5 / 1e-5), per-environment
sizes and SIGReg weights (Table 4), the planner (AdamW over candidates, 90 iterations with early
stop, macro-action prior from the last 4000 training macro-actions with 2nd-98th percentile
clipping, last-two-states cost at level 1, Eq. 6 subgoal matching, commit 2 blocks then replan,
Table 7 settings), the HWM and LeWM baselines, the Table 1 cost ablation and the probes.

Differs, because the paper does not say or the data is not public:
- **FourRoomDistractors** is the authors' own environment; it is rebuilt from §B. Wall thickness,
  door width, dot size, the four-door layout and the 8 px success radius are our choices.
- **AntMaze** trains on OGBench's released `visual-antmaze-medium-{stitch,explore}-v0` instead of
  the authors' larger re-collection (10.05M transitions). **Cube** uses OGBench's
  `visual-cube-single-play-v0` at 64 x 64 (patch 4) instead of LeWM's 224 px re-render.
- **Planning tasks** are sampled from held-out episodes with the paper's rules as closely as the data
  allows (FourRoom: 75 steps apart, diagonal rooms; AntMaze: >= 8 units apart; Cube: 20-step segments
  in which the cube is lifted), not the paper's exact task files.
- The horizon schedule caps each level's horizon by the remaining episode budget; the paper's "lower
  levels hold horizon two" rule is approximated. Subgoal weight beta = 0.5 (the paper gives it only
  for DROID). The level-1 action embedding width (64) is not given in the paper.
- **Not included:** Push-T (needs the DINO-WM dataset and simulator), DROID (§4.3; terabytes of
  video), the pixel decoders used only for figures, the frequency-gap analysis (Fig. 5) and the
  monotonicity table (Table 10). The inverse-dynamics term used on DROID is implemented
  (`idm.gamma` in a config) but off by default, as in the paper's simulated environments.

## Local tests

```bash
pip install torch numpy pyyaml pytest
python -m pytest -q
```

The tests check the clip layout against Table 3, the SIGReg floor on Gaussian data and its jump
under collapse, that sharded SIGReg equals the full-batch value and gradient, FourRoom walls and
door connectivity, end-to-end gradients from upper levels into the level-1 encoder, and that the
planner lowers its cost.
