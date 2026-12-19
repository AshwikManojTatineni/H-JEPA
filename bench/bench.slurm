#!/bin/bash

#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48GB
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/bench_%j.out
#SBATCH --error=logs/bench_%j.err

# Cube pose benchmark jobs (normally submitted through ./bench.sh), in the container with the
# authors' environment from ./official.sh install cube:
#   sbatch bench/bench.slurm tasks                     # generate the task set (CPU, bench/cpu_gl.sh)
#   sbatch bench/bench.slurm rollout <policy>          # harness rollouts, e.g. oracle, random (CPU)
#   sbatch --gres=gpu:1 bench/bench.slurm jepa <seed> <models...>   # their eval.py on the tasks (GPU)
# Results: /scratch/$USER/hjepa_work/bench/results/<method>/; table: logs/bench/summary.md.
set -euo pipefail

MODE=${1:?mode}
shift
WORK="/scratch/$USER/hjepa_work"
OFF="$WORK/official"
BENCH="$WORK/bench"
SIF_IMAGE="$WORK/pytorch_${HJEPA_IMAGE_TAG:-25.01-py3}.sif"
[ -f "$OFF/venv/pyvenv.cfg" ] || { echo "Missing $OFF/venv; run ./official.sh install cube first." >&2; exit 1; }

NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hjepa-bench-$SLURM_JOB_ID"
mkdir -p "$NODE_TMP" "$BENCH/results" "${SLURM_SUBMIT_DIR}/logs/bench"
export APPTAINER_TMPDIR="$NODE_TMP"
. "${SLURM_SUBMIT_DIR}/bench/gpu_guard.sh"  # stops the job if its 30-min GPU average stays under the cancel line
gpu_guard_start "${SLURM_SUBMIT_DIR}/logs/gpu_${SLURM_JOB_ID}.csv"
trap 'gpu_guard_stop; rm -rf "$NODE_TMP"' EXIT
NV=""; nvidia-smi -L >/dev/null 2>&1 && NV="--nv"  # with a GPU MuJoCo renders through EGL; without, on the CPU

apptainer exec $NV --containall \
  --env PYTHONUNBUFFERED=1 --env MODE="$MODE" --env ARGS="$*" --env TASKSET="${TASKSET:-cube_pose_v1}" \
  --env PER_BAND="${PER_BAND:-50}" --env BUDGET="${BUDGET:-100}" --env VIDEOS="${VIDEOS:-4}" \
  --env POLICY_KWARGS="${POLICY_KWARGS:-}" \
  -B "$OFF:/workspace/official:rw" -B "$BENCH:/workspace/bench:rw" \
  -B "${SLURM_SUBMIT_DIR}:/workspace/run:rw" -B "$NODE_TMP:/tmp:rw" \
  "$SIF_IMAGE" bash -c '
set -uo pipefail
O=/workspace/official
export PATH=$O/venv/bin:$PATH HOME=$O/userhome HJEPA_HOME=$O/home HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export PYTHONPATH=$O/repo:/workspace/run
if nvidia-smi -L >/dev/null 2>&1; then export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl; else . /workspace/run/bench/cpu_gl.sh; fi
python -c "import imageio_ffmpeg" 2>/dev/null || \
  UV_CACHE_DIR=$O/uv-cache $O/tools/bin/uv pip install -q --python $O/venv/bin/python imageio-ffmpeg || true
cd $O/repo/h_jepa
TASKS=/workspace/bench/$TASKSET.pt
set -- $ARGS
case $MODE in
  tasks)
    python /workspace/run/bench/make_tasks.py --out "$TASKS" --per_band "$PER_BAND" \
      --preview /workspace/run/logs/bench/${TASKSET}_preview.png || exit 1
    cp /workspace/bench/$TASKSET.json /workspace/run/logs/bench/ ;;
  rollout)
    policy=${1:?policy}; name=${2:-${policy##*:}}
    python /workspace/run/bench/harness.py --tasks "$TASKS" --policy "$policy" --policy_kwargs "$POLICY_KWARGS" \
      --budget "$BUDGET" --video "$VIDEOS" --out /workspace/bench/results/$TASKSET/$name || exit 1
    mkdir -p /workspace/run/logs/bench/videos/$name && cp -r /workspace/bench/results/$TASKSET/$name/videos/. /workspace/run/logs/bench/videos/$name/ ;;
  jepa)
    seed=${1:?seed}; shift
    nvidia-smi --query-gpu=name,memory.total --format=csv || true
    n=$(python -c "import json; print(len(json.load(open(\"/workspace/bench/$TASKSET.json\"))[\"tasks\"]))")
    failed=""
    for model in ${*:-lewm hjepa_l3}; do
      case $model in lewm) plan=flat ;; *_l*) plan=l${model##*_l} ;; *) echo "unknown model $model"; continue ;; esac
      run=$HJEPA_HOME/ckpts/cube/cube_$model/seed$seed
      out=/workspace/bench/results/$TASKSET/${model}_s$seed
      if [ -f "$out/metrics.yaml" ]; then echo "== $model seed $seed: done already, skipped"; else
        echo "== $model seed $seed planner $plan, $n tasks, budget $BUDGET ($(date +%H:%M))"
        python eval.py --config-name "cube_$plan" seed="$seed" policy="$run/cube_${model}_object.ckpt" \
          load_eval_trajs_path="$TASKS" eval.num_eval="$n" eval.eval_budget="$BUDGET" output.dir="$out" \
          || { failed="$failed $model"; continue; }
      fi
      if [ "$VIDEOS" -gt 0 ] && [ "$seed" = 42 ]; then
        python /workspace/run/scripts/official_video.py --env cube --model "$model" --seed "$seed" --tasks "$VIDEOS" \
          --tag pose --out /workspace/run/logs/bench/videos \
          load_eval_trajs_path="$TASKS" eval.eval_budget="$BUDGET" || true
      fi
    done
    [ -z "$failed" ] || { echo "FAILED:$failed" >&2; exit 1; } ;;
  *) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
python /workspace/run/bench/summary.py --root /workspace/bench/results/$TASKSET --tasks /workspace/bench/$TASKSET.json \
  --out /workspace/run/logs/bench/summary.md || true
'
