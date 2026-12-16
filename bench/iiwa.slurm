#!/bin/bash

#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64GB
#SBATCH --time=08:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/iiwa_%j.out
#SBATCH --error=logs/iiwa_%j.err

# KUKA iiwa 14 cube pushing: H-JEPA and LeWM trained from scratch on motor babbling with the authors'
# code, next to π0.5 (bench/vla.slurm with ROBOT=iiwa). Normally submitted through ./iiwa.sh. Only the
# modes that run a model get a GPU; the data job simulates and draws frames on the CPU (bench/cpu_gl.sh):
#   sbatch bench/iiwa.slurm data                      # CPU: robot model, babbling, task sets, oracle + random
#   sbatch bench/iiwa.slurm train <model> <seed>      # main_hjepa.py --config-name iiwa_<model> (resumes)
#   sbatch bench/iiwa.slurm eval <seed> <models...>  # their eval.py on both task sets (TASKSETS=...)
#   sbatch bench/iiwa.slurm rollout <taskset> <policy> [name]   # bench/harness.py with any policy
# Data: $HJEPA_HOME/iiwa_push_babble_{train,val}.h5 (HJEPA_HOME = official/home). Checkpoints:
# $HJEPA_HOME/ckpts/iiwa/iiwa_<model>/seed<seed>/. Tasks and results: /scratch/$USER/hjepa_work/bench/.
set -euo pipefail

MODE=${1:?mode}
shift
WORK="/scratch/$USER/hjepa_work"
OFF="$WORK/official"
BENCH="$WORK/bench"
SIF_IMAGE="$WORK/pytorch_${HJEPA_IMAGE_TAG:-25.01-py3}.sif"
MENAGERIE_COMMIT="${MENAGERIE_COMMIT:-c78175e250ba36b0c131b8886bdce64eb77bb22a}"  # mujoco_menagerie, kuka_iiwa_14 (BSD-3)
[ -f "$OFF/venv/pyvenv.cfg" ] || { echo "Missing $OFF/venv; run ./official.sh install cube first." >&2; exit 1; }

NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hjepa-iiwa-$SLURM_JOB_ID"
mkdir -p "$NODE_TMP" "$BENCH/results" "${SLURM_SUBMIT_DIR}/logs/iiwa"
export APPTAINER_TMPDIR="$NODE_TMP"
trap 'rm -rf "$NODE_TMP"' EXIT
NV=""; nvidia-smi -L >/dev/null 2>&1 && NV="--nv" && nvidia-smi --query-gpu=name,memory.total --format=csv

apptainer exec $NV --containall \
  --env PYTHONUNBUFFERED=1 --env MODE="$MODE" --env ARGS="$*" --env COMMIT="$MENAGERIE_COMMIT" \
  --env EPISODES="${EPISODES:-10000}" --env VAL="${VAL:-200}" --env PER_BAND="${PER_BAND:-50}" \
  --env N_OFFSET="${N_OFFSET:-150}" --env VIDEOS="${VIDEOS:-4}" --env CPUS="${SLURM_CPUS_PER_TASK:-8}" \
  --env POLICY_KWARGS="${POLICY_KWARGS:-}" --env TASKSETS="${TASKSETS:-iiwa_pose_v1 iiwa_offset_v1}" \
  -B "$OFF:/workspace/official:rw" -B "$BENCH:/workspace/bench:rw" \
  -B "${SLURM_SUBMIT_DIR}:/workspace/run:rw" -B "$NODE_TMP:/tmp:rw" \
  "$SIF_IMAGE" bash -c '
set -uo pipefail
O=/workspace/official B=/workspace/bench L=/workspace/run/logs/iiwa
export PATH=$O/venv/bin:$PATH HOME=$O/userhome HJEPA_HOME=$O/home HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export PYTHONPATH=$O/repo:/workspace/run
if nvidia-smi -L >/dev/null 2>&1; then export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl; else . /workspace/run/bench/cpu_gl.sh; fi
export IIWA_XML=$B/iiwa_menagerie/kuka_iiwa_14/iiwa14.xml
python -c "import imageio_ffmpeg" 2>/dev/null || \
  UV_CACHE_DIR=$O/uv-cache $O/tools/bin/uv pip install -q --python $O/venv/bin/python imageio-ffmpeg || true
# The iiwa configs next to the authors own (names all start with iiwa_, so nothing of theirs changes).
cp -r /workspace/run/bench/iiwa/config/train/. $O/repo/h_jepa/config/train/
cp /workspace/run/bench/iiwa/config/eval/*.yaml $O/repo/h_jepa/config/eval/
cd $O/repo/h_jepa
set -- $ARGS

budget() { python -c "import json; print(json.load(open(\"$B/$1.json\"))[\"eval_budget\"])"; }
ntasks() { python -c "import json; print(len(json.load(open(\"$B/$1.json\"))[\"tasks\"]))"; }
summary() {  # taskset
  python /workspace/run/bench/summary.py --root $B/results/$1 --tasks $B/$1.json --out $L/$1_summary.md || true
}
rollout() {  # taskset policy name
  python /workspace/run/bench/harness.py --env iiwa --tasks $B/$1.pt --policy "$2" --policy_kwargs "$POLICY_KWARGS" \
    --budget "$(budget $1)" --video "$VIDEOS" --out $B/results/$1/$3 || return 1
  mkdir -p $L/videos/$1/$3 && cp -r $B/results/$1/$3/videos/. $L/videos/$1/$3/
}

case $MODE in
data)
  # 1. The robot: KUKA iiwa 14 from MuJoCo Menagerie at a pinned commit (only that folder is fetched).
  if [ ! -f $IIWA_XML ]; then
    rm -rf $B/iiwa_menagerie
    git clone -q --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git $B/iiwa_menagerie
    git -C $B/iiwa_menagerie sparse-checkout set kuka_iiwa_14
    git -C $B/iiwa_menagerie checkout -q "$COMMIT" || exit 1
  fi
  git -C $B/iiwa_menagerie log --format="menagerie: %h %cd" -1
  # 2. Motor babbling: train and val splits for H-JEPA/LeWM (and, converted, for π0.5).
  if [ ! -f $HJEPA_HOME/iiwa_push_babble_val.h5 ]; then
    python /workspace/run/bench/iiwa/babble.py --out_dir $HJEPA_HOME --episodes "$EPISODES" --val "$VAL" \
      --workers "$CPUS" || exit 1
  fi
  cp $HJEPA_HOME/iiwa_push_babble_report.json $L/ 2>/dev/null || true
  # 3. Task sets: fixed poses, and start/goal pairs 25 steps apart from the held-out val babbling.
  python /workspace/run/bench/iiwa/make_tasks.py --kind pose --per_band "$PER_BAND" --out $B/iiwa_pose_v1.pt \
    --preview $L/iiwa_pose_v1_preview.png || exit 1
  python /workspace/run/bench/iiwa/make_tasks.py --kind offset --n "$N_OFFSET" --val $HJEPA_HOME/iiwa_push_babble_val.h5 \
    --out $B/iiwa_offset_v1.pt --preview $L/iiwa_offset_v1_preview.png || exit 1
  cp $B/iiwa_pose_v1.json $B/iiwa_offset_v1.json $L/
  # 4. Reference rollouts: scripted pusher with the true poses (upper reference) and random actions (floor).
  for ts in iiwa_pose_v1 iiwa_offset_v1; do
    rm -rf $B/results/$ts/oracle $B/results/$ts/random
    rollout $ts oracle oracle && rollout $ts random random || exit 1
    summary $ts
  done ;;
train)
  model=${1:?model}; seed=${2:?seed}
  nvidia-smi --query-gpu=name,memory.total --format=csv || true
  python main_hjepa.py --config-name "iiwa_$model" seed="$seed" num_workers=$(( CPUS > 2 ? CPUS - 2 : 1 )) || exit 1
  ls -la $HJEPA_HOME/ckpts/iiwa/iiwa_$model/seed$seed/ ;;
eval)
  seed=${1:?seed}; shift
  failed=""
  for ts in $TASKSETS; do
  n=$(ntasks $ts); bud=$(budget $ts)
  for model in ${*:-lewm hjepa_l3}; do
    case $model in lewm) plan=flat ;; *_l*) plan=l${model##*_l} ;; *) echo "unknown model $model"; continue ;; esac
    ckpt=$HJEPA_HOME/ckpts/iiwa/iiwa_$model/seed$seed/iiwa_${model}_object.ckpt
    [ -f $ckpt ] || { echo "== $model seed $seed: no checkpoint $ckpt (train it first)"; failed="$failed $model/$ts"; continue; }
    out=$B/results/$ts/${model}_s$seed
    if [ -f "$out/metrics.yaml" ]; then echo "== $model seed $seed: done already, skipped"; else
      echo "== $model seed $seed planner iiwa_$plan, $n tasks of $ts, budget $bud ($(date +%H:%M))"
      python eval.py --config-name "iiwa_$plan" seed="$seed" policy="$ckpt" load_eval_trajs_path=$B/$ts.pt \
        eval.num_eval="$n" eval.eval_budget="$bud" eval.goal_offset_steps=1 output.dir="$out" \
        || { failed="$failed $model/$ts"; continue; }
    fi
    if [ "$VIDEOS" -gt 0 ] && [ "$seed" = 42 ]; then
      python /workspace/run/scripts/official_video.py --env iiwa --model "$model" --seed "$seed" --tasks "$VIDEOS" \
        --tag "${ts#iiwa_}" --out $L/videos load_eval_trajs_path=$B/$ts.pt eval.eval_budget="$bud" \
        eval.goal_offset_steps=1 || true
    fi
  done
  summary $ts
  done
  [ -z "$failed" ] || { echo "FAILED:$failed" >&2; exit 1; } ;;
rollout)
  ts=${1:?taskset}; policy=${2:?policy}; name=${3:-${policy##*:}}
  rollout $ts "$policy" "$name" || exit 1
  summary $ts ;;
*) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
'
