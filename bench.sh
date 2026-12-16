#!/usr/bin/env bash
# Cube pose benchmark on Torch: the same start -> goal cube poses for every method (see bench/README.md).
# Needs ./official.sh install cube (the authors' environment and Cube checkpoints). Run from the repo root.
#
#   ./bench.sh tasks              # CPU job: generate the task set (150 tasks: near / mid / far)
#   ./bench.sh oracle             # CPU job: scripted expert with privileged state (upper reference)
#   ./bench.sh random             # CPU job: random actions (floor)
# These only simulate and draw frames, so they render on the CPU (bench/cpu_gl.sh) and hold no GPU:
# Torch cancels GPU jobs that leave the GPU idle.
#   ./bench.sh jepa               # GPU jobs, one per seed: LeWM and H-JEPA 3-level released checkpoints
#   ./bench.sh rollout <module:Class> [name]   # GPU job: any policy class through bench/harness.py
#                                 #   (constructor arguments as JSON: POLICY_KWARGS='{"ckpt": "..."}')
#   ./bench.sh summary            # table per method and band -> logs/bench/summary.md
#
# Overrides: SEEDS="42 43 44"  MODELS="lewm hjepa_l3"  BUDGET=100 (steps per task)  PER_BAND=50
#   VIDEOS=4 (first N tasks recorded)  TASKSET=cube_pose_v1  TIME=hh:mm:ss  AFTER=<job id>

set -euo pipefail
mkdir -p logs/bench
SUBMIT=(sbatch --job-name="hjepa_${USER}" --mail-user="${USER}@nyu.edu" --parsable)
[ -n "${AFTER:-}" ] && SUBMIT+=(--dependency="afterok:$AFTER")
EXPORT="ALL,TASKSET=${TASKSET:-cube_pose_v1},BUDGET=${BUDGET:-100},PER_BAND=${PER_BAND:-50},VIDEOS=${VIDEOS:-4}"

case "${1:-}" in
  tasks)
    ID=$("${SUBMIT[@]}" --time="${TIME:-01:00:00}" --export="$EXPORT" bench/bench.slurm tasks)
    echo "Submitted task generation ${ID%%;*}; preview: logs/bench/${TASKSET:-cube_pose_v1}_preview.png"
    echo "To queue work behind it: AFTER=${ID%%;*} ./bench.sh oracle|jepa"
    ;;
  oracle|random)
    ID=$("${SUBMIT[@]}" --time="${TIME:-02:00:00}" --export="$EXPORT" bench/bench.slurm rollout "$1")
    echo "Submitted $1 rollouts: job ${ID%%;*}"
    ;;
  rollout)
    ID=$("${SUBMIT[@]}" --time="${TIME:-08:00:00}" --gres=gpu:1 --export="$EXPORT" \
      bench/bench.slurm rollout "${2:?policy module:Class}" ${3:-})
    echo "Submitted rollouts of $2: job ${ID%%;*}"
    ;;
  jepa)
    MODELS="${MODELS:-lewm hjepa_l3}"
    n=$(wc -w <<< "$MODELS")
    for seed in ${SEEDS:-42 43 44}; do
      ID=$("${SUBMIT[@]}" --time="${TIME:-$(printf '%02d:00:00' $(( 3 * n + 1 )))}" --gres=gpu:1 --cpus-per-task=10 --mem=64GB \
        --export="$EXPORT" bench/bench.slurm jepa "$seed" $MODELS)
      echo "  seed $seed: job ${ID%%;*} ($MODELS)"
    done
    ;;
  summary)
    python3 bench/summary.py --out logs/bench/summary.md
    ;;
  *)
    echo "Usage: ./bench.sh tasks | oracle | random | jepa | rollout <module:Class> [name] | summary   (see the header)" >&2
    exit 1
    ;;
esac
