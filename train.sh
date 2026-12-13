#!/usr/bin/env bash
# Submit H-JEPA jobs on Torch (run from the repo root on a login node).
#
#   ./train.sh smoke [env]          # ~2 min: tiny 2-level run, 3 planning tasks, small probe
#   ./train.sh [env]                # the paper's depth comparison for one env (default fourroom):
#                                   #   one GPU job per model and seed (train, then evaluate),
#                                   #   then tables and figures (CPU) once they all finish
#   ./train.sh train <env> <model> <levels> <seed> [train.py args]     # one run (train + evaluate)
#   ./train.sh eval <run_dir> [evaluate.py args]                       # evaluate one run again
#   ./train.sh report <results_dir>                                    # tables and figures again
#
# Environment overrides:
#   MODELS="lewm:1 hjepa:2 hjepa:3 hjepa:4 hwm:2 hwm:3 hwm:4"   SEEDS="42 43 44"
#   e.g. MODELS="lewm:1 hjepa:2 hjepa:3" SEEDS=42 ./train.sh   # 3 GPU jobs + 1 CPU job
#   TRAIN_TIME=12:00:00  EVAL_TIME=12:00:00  GPUS=1  GRES=gpu:1  EVAL=0 (train only)

set -euo pipefail
mkdir -p logs
SUBMIT=(sbatch --job-name="hjepa_${USER}" --mail-user="${USER}@nyu.edu" --parsable)
ENVS="fourroom antmaze cube"

default_time() {  # training wall time per environment (one L40S/H100-class GPU)
  case "$1" in antmaze) echo 24:00:00 ;; cube) echo 08:00:00 ;; *) echo 12:00:00 ;; esac
}

submit_train() {  # env model levels seed run [args] -> job id
  local env=$1 model=$2 levels=$3 seed=$4 run=$5; shift 5
  local gpus="${GPUS:-1}"
  "${SUBMIT[@]}" --time="${TRAIN_TIME:-$(default_time "$env")}" --gres="${GRES:-gpu:$gpus}" \
    --export="ALL,GPUS=$gpus,EVAL=${EVAL:-1}" train.slurm train "$env" "$model" "$levels" "$seed" "$run" "$@"
}

submit_eval() {  # run dependency [args] -> job id
  local run=$1 dep=$2; shift 2
  "${SUBMIT[@]}" --time="${EVAL_TIME:-12:00:00}" ${dep:+--dependency=afterok:$dep} \
    train.slurm eval "$run" "$@"
}

case "${1:-}" in
  smoke)
    ID=$("${SUBMIT[@]}" --time=01:00:00 train.slurm smoke "${2:-fourroom}")
    echo "Submitted smoke test ${ID%%;*}; follow it with: tail -F logs/train_${ID%%;*}.out"
    ;;
  train)
    [ "$#" -ge 5 ] || { echo "Usage: ./train.sh train <env> <model> <levels> <seed> [args]" >&2; exit 1; }
    env=$2 model=$3 levels=$4 seed=$5; shift 5
    run="logs/runs/${env}_${model}_L${levels}_s${seed}"
    ID=$(submit_train "$env" "$model" "$levels" "$seed" "$run" "$@")
    echo "Submitted train ${ID%%;*} -> $run (resubmitting the same command resumes from $run/last.pt)"
    ;;
  eval)
    [ -d "${2:-}" ] || { echo "Usage: ./train.sh eval <run_dir> [args]" >&2; exit 1; }
    run=$2; shift 2
    ID=$(submit_eval "$run" "" "$@")
    echo "Submitted eval ${ID%%;*} for $run"
    ;;
  report|post)
    [ -d "${2:-}" ] || { echo "Usage: ./train.sh report logs/results/<date>_<env>" >&2; exit 1; }
    ID=$("${SUBMIT[@]}" --export="ALL,RESULTS=$2" post.slurm)
    echo "Submitted report ${ID%%;*} for $2"
    ;;
  ""|fourroom|antmaze|cube)
    env="${1:-fourroom}"
    MODELS="${MODELS:-lewm:1 hjepa:2 hjepa:3 hjepa:4 hwm:2 hwm:3 hwm:4}"
    SEEDS="${SEEDS:-42 43 44}"
    RESULTS="logs/results/$(date +%Y-%m-%d_%H-%M-%S)_$env"
    mkdir -p "$RESULTS/runs"
    jobs=()
    for ms in $MODELS; do
      model="${ms%%:*}" levels="${ms##*:}"
      for seed in $SEEDS; do
        run="$RESULTS/runs/${model}_L${levels}_s${seed}"
        T=$(submit_train "$env" "$model" "$levels" "$seed" "$run")
        jobs+=("${T%%;*}")
        echo "  $model L=$levels seed=$seed: job ${T%%;*} (train, then evaluate)"
      done
    done
    P=$("${SUBMIT[@]}" --export="ALL,RESULTS=$RESULTS" --dependency="afterany:$(IFS=:; echo "${jobs[*]}")" post.slurm)
    echo "Submitted ${#jobs[@]} GPU jobs -> report ${P%%;*}"
    echo "Everything lands in $RESULTS"
    ;;
  *)
    echo "Unknown command '$1'. Environments: $ENVS. See the header of train.sh." >&2
    exit 1
    ;;
esac
