#!/bin/bash

#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64GB
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/official_eval_%j.out
#SBATCH --error=logs/official_eval_%j.err

# Planning evaluation of the authors' released checkpoints with their own eval.py (GPU).
# Usage (normally through ./official.sh eval): sbatch official_eval.slurm <env> <seed> [models...]
#   models default to all seven: lewm hjepa_l2 hjepa_l3 hjepa_l4 hwm_l2 hwm_l3 hwm_l4
#   LADDER=1 also runs the cost ladder (Tables 1 and 9) for the H-JEPA models.
#   VIDEO_TASKS=N records the first N tasks per model as videos instead (logs/official/videos/).
# Same commands as their scripts/eval_depth.sh and eval_cost_ladder.sh: model and planner seed
# paired, results in <ckpt dir>/eval_<planner>/metrics.yaml. A finished eval is skipped, and an
# interrupted one resumes from its last finished chunk of tasks, so resubmitting is safe.
set -euo pipefail

ENV=${1:?env}
SEED=${2:?seed}
shift 2
MODELS="${*:-lewm hjepa_l2 hjepa_l3 hjepa_l4 hwm_l2 hwm_l3 hwm_l4}"
WORK="/scratch/$USER/hjepa_work"
OFF="$WORK/official"
SIF_IMAGE="$WORK/pytorch_${HJEPA_IMAGE_TAG:-25.01-py3}.sif"
# venv/bin/python links to the interpreter's path inside the container, so check pyvenv.cfg instead.
[ -f "$OFF/venv/pyvenv.cfg" ] || { echo "Missing $OFF/venv; run ./official.sh install $ENV first." >&2; exit 1; }
[ -d "$OFF/home/ckpts/$ENV" ] || { echo "No $ENV checkpoints; run ./official.sh install $ENV first." >&2; exit 1; }

NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hjepa-official-$SLURM_JOB_ID"
mkdir -p "$NODE_TMP" "${SLURM_SUBMIT_DIR}/logs/official"
export APPTAINER_TMPDIR="$NODE_TMP"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 \
  > "${SLURM_SUBMIT_DIR}/logs/gpu_${SLURM_JOB_ID}.csv" 2>/dev/null &
GPU_LOG=$!
. "${SLURM_SUBMIT_DIR}/bench/gpu_guard.sh"  # stops the job if its 30-min GPU average stays under the cancel line
gpu_guard_start "${SLURM_SUBMIT_DIR}/logs/gpu_${SLURM_JOB_ID}.csv"
trap 'kill $GPU_LOG 2>/dev/null || true; gpu_guard_stop; rm -rf "$NODE_TMP"' EXIT

status=0
apptainer exec --nv --containall \
  --env PYTHONUNBUFFERED=1 --env ENV="$ENV" --env SEED="$SEED" --env MODELS="$MODELS" --env LADDER="${LADDER:-0}" --env VIDEO_TASKS="${VIDEO_TASKS:-0}" \
  -B "$OFF:/workspace/official:rw" -B "${SLURM_SUBMIT_DIR}:/workspace/run:rw" -B "$NODE_TMP:/tmp:rw" \
  "$SIF_IMAGE" bash -c '
set -uo pipefail
O=/workspace/official
export PATH=$O/venv/bin:$PATH HOME=$O/userhome HJEPA_HOME=$O/home HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
cd $O/repo/h_jepa
python -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 1

if [ "$VIDEO_TASKS" -gt 0 ]; then  # record episodes as videos, no evaluation
  python -c "import imageio_ffmpeg" 2>/dev/null || \
    UV_CACHE_DIR=$O/uv-cache $O/tools/bin/uv pip install -q --python $O/venv/bin/python imageio-ffmpeg || true
  failed=""
  for model in $MODELS; do
    echo "== video: $model seed $SEED, first $VIDEO_TASKS tasks ($(date +%H:%M))"
    python /workspace/run/scripts/official_video.py --env "$ENV" --model "$model" --seed "$SEED" \
      --tasks "$VIDEO_TASKS" --out /workspace/run/logs/official/videos || failed="$failed $model"
  done
  [ -z "$failed" ] || { echo "FAILED:$failed" >&2; exit 1; }
  exit 0
fi

failed=""
for model in $MODELS; do
  case $model in
    lewm) plans=flat ;;
    hjepa_l*|hwm_l*) n=${model##*_l}; plans=l$n ;;
    *) echo "unknown model $model" >&2; failed="$failed $model"; continue ;;
  esac
  if [ "$LADDER" = 1 ] && [ "${model%_l*}" = hjepa ]; then
    plans="$plans flat $(seq -f "l%g_project" 2 "$n")"
  fi
  run=$HJEPA_HOME/ckpts/$ENV/${ENV}_$model/seed$SEED
  for plan in $plans; do
    if [ -f "$run/eval_$plan/metrics.yaml" ]; then
      echo "== $model seed $SEED planner $plan: done already, skipped"; continue
    fi
    echo "== $model seed $SEED planner $plan ($(date +%H:%M))"
    python eval.py --config-name "${ENV}_${plan}" seed="$SEED" \
      policy="$run/${ENV}_${model}_object.ckpt" output.dir="$run/eval_$plan" \
      || failed="$failed $model/$plan"
  done
done

python /workspace/run/scripts/official_summary.py --root "$HJEPA_HOME/ckpts" \
  --out /workspace/run/logs/official/summary.md || true
[ -z "$failed" ] || { echo "FAILED:$failed" >&2; exit 1; }
' || status=$?

kill $GPU_LOG 2>/dev/null || true
awk -F', ' 'NR > 1 { gsub(/ %/, "", $2); s += $2; n++ } END { if (n) printf "Mean GPU use %.0f %% over %d samples\n", s / n, n }' \
  "${SLURM_SUBMIT_DIR}/logs/gpu_${SLURM_JOB_ID}.csv" || true
exit $status
