#!/bin/bash

#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

# Usage (normally through ./train.sh):
#   sbatch train.slurm train <env> <model> <levels> <seed> <run_dir> [extra train.py args]
#     (then evaluates the run in the same job: probe, planning, cost ablation; EVAL=0 skips it)
#   sbatch train.slurm eval  <run_dir> [extra evaluate.py args]
#   sbatch train.slurm smoke [env]
# GPUS=4 runs train.py under torchrun on 4 GPUs (request them with --gres=gpu:4).

set -euo pipefail

MODE="${1:-smoke}"
[ "$#" -gt 0 ] && shift
WORK="/scratch/$USER/hjepa_work"
SIF_IMAGE="$WORK/pytorch_${HJEPA_IMAGE_TAG:-25.01-py3}.sif"
[ -f "$SIF_IMAGE" ] || { echo "Missing $SIF_IMAGE; run ./install.sh first." >&2; exit 1; }
[ -x "$WORK/venv/bin/python" ] || { echo "Missing $WORK/venv; run ./install.sh first." >&2; exit 1; }

export APPTAINERENV_MODE="$MODE"
export APPTAINERENV_ARGS="$*"
export APPTAINERENV_GPUS="${GPUS:-1}"
export APPTAINERENV_EVAL="${EVAL:-1}"
export APPTAINERENV_HJEPA_DATA=/workspace/work/data
export APPTAINERENV_PYTHONUNBUFFERED=1
export APPTAINERENV_MUJOCO_GL=egl

NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hjepa-$SLURM_JOB_ID"
mkdir -p "$NODE_TMP"
export APPTAINER_TMPDIR="$NODE_TMP"
export APPTAINER_CACHEDIR="$NODE_TMP/apptainer-cache"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 \
  > "${SLURM_SUBMIT_DIR}/logs/gpu_${SLURM_JOB_ID}.csv" 2>/dev/null &
GPU_LOG=$!
. "${SLURM_SUBMIT_DIR}/bench/gpu_guard.sh"  # stops the job if its 30-min GPU average stays under the cancel line
gpu_guard_start "${SLURM_SUBMIT_DIR}/logs/gpu_${SLURM_JOB_ID}.csv"
trap 'kill $GPU_LOG 2>/dev/null || true; gpu_guard_stop; rm -rf "$NODE_TMP"' EXIT

apptainer exec --nv --containall \
  -B "${SLURM_SUBMIT_DIR}:/workspace/run:rw" \
  -B "$WORK:/workspace/work:rw" \
  -B "$NODE_TMP:/tmp:rw" \
  "$SIF_IMAGE" bash -c '
set -euo pipefail
source /workspace/work/venv/bin/activate
cd /workspace/run
set -- $ARGS
python -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0))"

train() {
  if [ "$GPUS" -gt 1 ]; then
    torchrun --standalone --nproc_per_node "$GPUS" scripts/train.py "$@"
  else
    python scripts/train.py "$@"
  fi
}

case "$MODE" in
  train)
    env=$1 model=$2 levels=$3 seed=$4 run=$5; shift 5
    train --env "$env" --model "$model" --levels "$levels" --seed "$seed" --out "$run" "$@"
    if [ "$EVAL" = 1 ]; then
      python scripts/evaluate.py --run "$run" --probe --plan --ablate
    fi
    ;;
  eval)
    run=$1; shift
    python scripts/evaluate.py --run "$run" --probe --plan --ablate "$@"
    ;;
  smoke)
    env=${1:-fourroom}
    run=logs/smoke/$(date +%Y-%m-%d_%H-%M-%S)_$env
    # Two-level H-JEPA, 300 steps, then 3 planning tasks and a small probe: checks data,
    # training, planning and probing end to end. Numbers are not meaningful.
    train --env "$env" --model hjepa --levels 2 --seed 0 --out "$run" --max_steps 300 --log_every 25
    python scripts/evaluate.py --run "$run" --plan --probe --tasks 3 \
      --set plan.iters=20 data.probe_train=5000 data.probe_eval=1000 data.probe_epochs=3
    ;;
  *)
    echo "unknown mode $MODE (train | eval | smoke)" >&2; exit 2
    ;;
esac
'

kill $GPU_LOG 2>/dev/null || true
awk -F', ' 'NR > 1 { gsub(/ %/, "", $2); s += $2; n++ } END { if (n) printf "Mean GPU use %.0f %% over %d min\n", s / n, n }' \
  "${SLURM_SUBMIT_DIR}/logs/gpu_${SLURM_JOB_ID}.csv" || true
