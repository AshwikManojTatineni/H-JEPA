#!/usr/bin/env bash
# π0.5 (openpi) fine-tuned on Cube and scored on the Cube pose benchmark (see bench/README.md).
# Needs ./install.sh, ./official.sh install cube and ./bench.sh tasks. Run from the repo root.
#
#   ./vla.sh setup              # CPU job, once: openpi env, Cube training data, π0.5 base weights (~3-5 h)
#   ./vla.sh convert            # CPU job: goal-image LeRobot dataset + normalisation stats (~6-12 h)
#   ./vla.sh train [exp]        # GPU job (H200): fine-tune π0.5, 20k steps, batch 64 (exp default run1)
#   ./vla.sh smoke              # GPU job (~15 min): whole pipeline with a tiny dummy model, after convert
#   ./vla.sh eval [exp] [step]  # GPU job: serve the checkpoint and run the 150 benchmark tasks
#   ./vla.sh all [exp]          # setup -> convert -> smoke -> train -> eval, each waiting for the previous one
#
# The iiwa 14 comparison uses this too, through ./iiwa.sh pi05 ... (which sets ROBOT=iiwa).
# Overrides: EPISODES=9800 (training episodes converted)  STEPS=20000  BATCH=64
#   GPU="--gres=gpu:h200:1" (train)  TRAIN_MEM=128GB  TIME=hh:mm:ss  AFTER=<job id>  BUDGET=100  VIDEOS=4
# Training needs the extra RAM: each checkpoint save copies the whole train state (~50 GB) into host memory; the first save peaked just above 96 GB.

set -euo pipefail
mkdir -p logs/bench
SUBMIT=(sbatch --job-name="hjepa_${USER}" --mail-user="${USER}@nyu.edu" --parsable)
EXPORT="ALL,ROBOT=${ROBOT:-cube},EPISODES=${EPISODES:-9800},STEPS=${STEPS:-20000},BATCH=${BATCH:-64},BUDGET=${BUDGET:-100},VIDEOS=${VIDEOS:-4}"
read -r -a TRAIN_GPU <<< "${GPU:---gres=gpu:h200:1}"
TRAIN_GPU+=(--mem="${TRAIN_MEM:-128GB}")

submit() {  # after-job-id time [sbatch options...] -- mode args...
  local after=$1 time=$2; shift 2
  local dep=(); [ -n "$after" ] && dep=(--dependency="afterok:$after")
  local id; id=$("${SUBMIT[@]}" "${dep[@]}" --time="${TIME:-$time}" --export="$EXPORT" "$@")
  echo "${id%%;*}"
}

case "${1:-}" in
  setup)   ID=$(submit "${AFTER:-}" 08:00:00 bench/vla.slurm setup);   echo "setup: job $ID" ;;
  convert) ID=$(submit "${AFTER:-}" 24:00:00 bench/vla.slurm convert); echo "convert: job $ID" ;;
  train)   ID=$(submit "${AFTER:-}" 24:00:00 "${TRAIN_GPU[@]}" bench/vla.slurm train "${2:-run1}"); echo "train: job $ID" ;;
  smoke)   ID=$(submit "${AFTER:-}" 01:00:00 --gres=gpu:1 bench/vla.slurm smoke); echo "smoke: job $ID" ;;
  eval)    ID=$(submit "${AFTER:-}" 06:00:00 --gres=gpu:1 bench/vla.slurm eval "${2:-run1}" ${3:-}); echo "eval: job $ID" ;;
  all)
    exp="${2:-run1}"
    S=$(submit "${AFTER:-}" 08:00:00 bench/vla.slurm setup)
    C=$(submit "$S" 24:00:00 bench/vla.slurm convert)
    K=$(submit "$C" 01:00:00 --gres=gpu:1 bench/vla.slurm smoke)
    T=$(submit "$K" 24:00:00 "${TRAIN_GPU[@]}" bench/vla.slurm train "$exp")
    E=$(submit "$T" 06:00:00 --gres=gpu:1 bench/vla.slurm eval "$exp")
    echo "setup $S -> convert $C -> smoke $K -> train $T -> eval $E   (logs/vla_<job>.out)"
    ;;
  *)
    echo "Usage: ./vla.sh setup | convert | smoke | train [exp] | eval [exp] [step] | all [exp]   (see the header)" >&2
    exit 1
    ;;
esac
