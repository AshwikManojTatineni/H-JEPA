#!/bin/bash

#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/xemb_%j.out
#SBATCH --error=logs/xemb_%j.err

# Cross-embodiment: the released Cube H-JEPA / LeWM weights, frozen, on other arms (docs/cross_embodiment.md).
# Normally submitted through ./xemb.sh. Only the jobs that run a model get a GPU; the others simulate and
# draw frames on the CPU (bench/cpu_gl.sh):
#   sbatch bench/xemb.slurm setup                 # CPU: MuJoCo Menagerie (iiwa 14, Panda) at a pinned commit
#   sbatch bench/xemb.slurm tasks                 # CPU: rebuild both Cube task sets for every arm, tracking check
#   sbatch bench/xemb.slurm refs                  # CPU: scripted expert and random actions, every arm and set
#   sbatch --gres=gpu:1 bench/xemb.slurm jepa <arm> <seed> [models]   # their eval.py, both sets
#   sbatch bench/xemb.slurm shift                 # CPU: latent-shift check (does the encoder see the arm?)
#   sbatch bench/xemb.slurm ftdata                # CPU: scripted-expert Cube data recorded on the Franka
#   sbatch --gres=gpu:1 bench/xemb.slurm finetune <seed>  # GPU: released H-JEPA fine-tuned on that data
#   sbatch bench/xemb.slurm selfmodel             # CPU: motor-babbling body model per arm, expert through it
# LOW="known selfmodel" makes jepa run the arm IK (A), the babbled body model (B), or both.
# π0.5 runs through bench/vla.slurm with ARM=<arm> (./xemb.sh pi05). Results: bench/results/xemb_<set>_<arm>/.
set -euo pipefail

MODE=${1:?mode}
shift
WORK="/scratch/$USER/hjepa_work"
OFF="$WORK/official"
BENCH="$WORK/bench"
SIF_IMAGE="$WORK/pytorch_${HJEPA_IMAGE_TAG:-25.01-py3}.sif"
MENAGERIE_COMMIT="${MENAGERIE_COMMIT:-c78175e250ba36b0c131b8886bdce64eb77bb22a}"  # mujoco_menagerie (BSD-3 / Apache-2.0)
[ -f "$OFF/venv/pyvenv.cfg" ] || { echo "Missing $OFF/venv; run ./official.sh install cube first." >&2; exit 1; }

NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hjepa-xemb-$SLURM_JOB_ID"
mkdir -p "$NODE_TMP" "$BENCH/results" "${SLURM_SUBMIT_DIR}/logs/xemb"
export APPTAINER_TMPDIR="$NODE_TMP"
trap 'rm -rf "$NODE_TMP"' EXIT
NV=""; nvidia-smi -L >/dev/null 2>&1 && NV="--nv" && nvidia-smi --query-gpu=name,memory.total --format=csv

apptainer exec $NV --containall \
  --env PYTHONUNBUFFERED=1 --env MODE="$MODE" --env ARGS="$*" --env COMMIT="$MENAGERIE_COMMIT" \
  --env VIDEOS="${VIDEOS:-4}" --env SCENES="${SCENES:-300}" --env PERTURBED="${PERTURBED:-100}" --env CPUS="${SLURM_CPUS_PER_TASK:-8}" --env ARMS="${ARMS:-ur5e iiwa14 panda}" \
  --env LOW="${LOW:-known}" --env PAR="${PAR:-8}" --env SHARDS="${SHARDS:-4}" --env JOB="${SLURM_JOB_ID}" --env FT_ARM="${FT_ARM:-panda}" --env EPISODES="${EPISODES:-2000}" --env FT_SMOKE="${FT_SMOKE:-0}" \
  -B "$OFF:/workspace/official:rw" -B "$BENCH:/workspace/bench:rw" \
  -B "${SLURM_SUBMIT_DIR}:/workspace/run:rw" -B "$NODE_TMP:/tmp:rw" \
  "$SIF_IMAGE" bash -c '
set -uo pipefail
O=/workspace/official B=/workspace/bench L=/workspace/run/logs/xemb
export PATH=$O/venv/bin:$PATH HOME=$O/userhome HJEPA_HOME=$O/home HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export PYTHONPATH=$O/repo:/workspace/run XEMB_MENAGERIE=$B/menagerie XEMB_SELFMODEL_DIR=$B/selfmodel
if nvidia-smi -L >/dev/null 2>&1; then export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl; else . /workspace/run/bench/cpu_gl.sh; fi
. /workspace/run/bench/gpu_guard.sh
gpu_guard_start $L/gpu_$JOB.csv  # GPU jobs only; stops the job if its 30-min GPU average stays under the cancel line
trap "gpu_guard_stop; gpu_guard_report $L/gpu_$JOB.csv" EXIT
python -c "import imageio_ffmpeg" 2>/dev/null || \
  UV_CACHE_DIR=$O/uv-cache $O/tools/bin/uv pip install -q --python $O/venv/bin/python imageio-ffmpeg || true
cd $O/repo/h_jepa
set -- $ARGS
OFFICIAL=$O/repo/h_jepa/assets/eval_trajs/ogbench/goal_offset_20_pickup_val.pt
POSE=$B/cube_pose_v1.pt
budget() { python -c "import json; print(json.load(open(\"$B/$1.json\"))[\"eval_budget\"])"; }
ntasks() { python -c "import json; print(len(json.load(open(\"$B/$1.json\"))[\"tasks\"]))"; }
tables() {  # per-set tables and the cross-arm table
  for f in $B/xemb_*_*.json; do ts=$(basename $f .json)
    [ -d $B/results/$ts ] && python /workspace/run/bench/summary.py --root $B/results/$ts --tasks $f --out $L/${ts}_summary.md >/dev/null 2>&1
  done
  python /workspace/run/bench/xemb/summary.py --bench $B --out $L/summary.md >/dev/null || true
}

case $MODE in
setup)
  if [ ! -f $B/menagerie/franka_emika_panda/panda_nohand.xml ] || [ ! -f $B/menagerie/kuka_iiwa_14/iiwa14.xml ]; then
    rm -rf $B/menagerie
    git clone -q --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git $B/menagerie
    git -C $B/menagerie sparse-checkout set kuka_iiwa_14 franka_emika_panda
    git -C $B/menagerie checkout -q "$COMMIT" || exit 1
  fi
  git -C $B/menagerie log --format="menagerie: %h %cd" -1
  [ -f $OFFICIAL ] || { echo "Missing $OFFICIAL: run ./official.sh install cube" >&2; exit 1; }
  [ -f $POSE ] || echo "Note: $POSE missing (./bench.sh tasks makes it); only the official set will be rebuilt."
  python -c "import bench.xemb.env as X; [print(a, X.arm_xml(a)) for a in X.ARMS if a != \"ur5e\"]" || exit 1 ;;
tasks)
  # Rebuild both sets for every arm (in parallel), then check the arms follow commands like the UR5e.
  pids=()
  for arm in $ARMS; do
    python /workspace/run/bench/xemb/make_tasks.py --src $OFFICIAL --arm $arm --budget 30 \
      --out $B/xemb_official_$arm.pt --preview $L/xemb_official_${arm}_preview.png > $L/tasks_official_$arm.log 2>&1 & pids+=($!)
    if [ -f $POSE ]; then
      python /workspace/run/bench/xemb/make_tasks.py --src $POSE --arm $arm --budget 100 \
        --out $B/xemb_pose_$arm.pt --preview $L/xemb_pose_${arm}_preview.png > $L/tasks_pose_$arm.log 2>&1 & pids+=($!)
    fi
  done
  failed=0; for p in "${pids[@]}"; do wait $p || failed=1; done
  tail -n1 $L/tasks_*.log
  cp $B/xemb_*_*.json $L/ 2>/dev/null || true
  python /workspace/run/bench/xemb/check_tracking.py --arms $ARMS --compare --out $L/tracking.json || failed=1
  exit $failed ;;
refs)
  # Scripted expert (true poses, same 5-D commands) and random actions, every arm and set, in parallel.
  pids=()
  for f in $B/xemb_*_*.pt; do ts=$(basename $f .pt); arm=${ts##*_}
    for pol in oracle random; do
      rm -rf $B/results/$ts/$pol
      python /workspace/run/bench/harness.py --arm $arm --tasks $f --policy $pol --budget $(budget $ts) \
        --video $VIDEOS --out $B/results/$ts/$pol > $L/refs_${ts}_$pol.log 2>&1 & pids+=($!)
      while [ $(jobs -rp | wc -l) -ge $CPUS ]; do sleep 5; done
    done
  done
  failed=0; for p in "${pids[@]}"; do wait $p || failed=1; done
  for f in $B/xemb_*_*.pt; do ts=$(basename $f .pt)
    for pol in oracle random; do
      mkdir -p $L/videos/$ts/$pol && cp -r $B/results/$ts/$pol/videos/. $L/videos/$ts/$pol/ 2>/dev/null
      echo "$ts $pol: $(tail -n1 $L/refs_${ts}_$pol.log | cut -c1-160)"
    done
  done
  tables; exit $failed ;;
jepa)
  # Keeps the GPU busy: every (low level, task set, model) evaluation is split into SHARDS task shards and
  # PAR shard evaluations run side by side (one alone leaves the GPU mostly idle while the CPU steps the
  # simulator). Shards that finished are kept, so a rerun continues. The GPU guard stops the job if its
  # 30-min GPU average still falls under the cancel threshold.
  arm=${1:?arm}; seed=${2:?seed}; shift 2
  K=${SHARDS:-4}
  for ts in xemb_official_$arm xemb_pose_$arm; do
    [ -f $B/$ts.pt ] && python /workspace/run/bench/xemb/shard.py split $B/$ts.pt $K $B/shards >/dev/null
  done
  eval_shard() {  # low ts model i
    local low=$1 ts=$2 model=$3 i=$4 SUF="" TAG="" plan ckpt out n bud task
    [ "$low" = selfmodel ] && SUF="-selfmodel" TAG="_selfmodel"
    if [ "$model" = lewm ]; then plan=flat; else [[ $model =~ _l([0-9]+) ]] && plan=l${BASH_REMATCH[1]}; fi
    ckpt=$HJEPA_HOME/ckpts/cube/cube_$model/seed$seed/cube_${model}_object.ckpt
    out=$B/results/$ts/${model}${TAG}_s$seed/shards/$i; task=$B/shards/${ts}_${i}of$K.pt
    n=$(python -c "import torch; print(len(torch.load(\"$task\", weights_only=False)[\"data\"]))"); bud=$(budget $ts)
    echo "== $model seed $seed on $arm ($low): shard $i of $K, $n tasks of $ts, budget $bud ($(date +%H:%M))"
    OMP_NUM_THREADS=2 python eval.py --config-name "cube_$plan" seed="$seed" policy="$ckpt" \
      world.env_name="bench.xemb.env:swm/XembCube-$arm$SUF-v0" load_eval_trajs_path=$task \
      eval.num_eval="$n" eval.eval_budget="$bud" eval.goal_offset_steps=1 output.dir="$out"
  }
  video() {  # low ts model
    local low=$1 ts=$2 model=$3 SUF="" TAG=""
    [ "$low" = selfmodel ] && SUF="-selfmodel" TAG="_selfmodel"
    python /workspace/run/scripts/official_video.py --env cube --model "$model" --seed "$seed" --tasks "$VIDEOS" \
      --tag "$ts$TAG" --out $L/videos world.env_name="bench.xemb.env:swm/XembCube-$arm$SUF-v0" \
      load_eval_trajs_path=$B/$ts.pt eval.eval_budget="$(budget $ts)" eval.goal_offset_steps=1
  }
  pids=()
  running() { local c=0 p; for p in "${pids[@]}"; do kill -0 $p 2>/dev/null && c=$((c + 1)); done; echo $c; }
  queue() {  # command args...: start in the background once fewer than PAR are running (own log each)
    while [ $(running) -ge ${PAR:-8} ]; do sleep 10; done
    "$@" > $L/jepa_${arm}_s${seed}_$(IFS=_; echo "$*").log 2>&1 &
    pids+=($!)
  }
  wait_all() { local p; for p in "${pids[@]}"; do wait $p; done; pids=(); }  # not the GPU guard
  runs=()
  for low in $LOW; do for ts in xemb_official_$arm xemb_pose_$arm; do [ -f $B/$ts.pt ] || continue
    for model in ${*:-lewm hjepa_l3}; do
      [ "$model" = lewm ] || [[ $model =~ _l[0-9]+ ]] || { echo "unknown model $model"; continue; }
      ckpt=$HJEPA_HOME/ckpts/cube/cube_$model/seed$seed/cube_${model}_object.ckpt
      [ -f "$ckpt" ] || { echo "== $model: no checkpoint at $ckpt, skipped"; continue; }
      dir=$B/results/$ts/${model}$([ "$low" = selfmodel ] && echo _selfmodel)_s$seed
      [ -f $dir/metrics.yaml ] && { echo "== $model $low $ts: done already, skipped"; continue; }
      runs+=("$low $ts $model")
      for i in $(seq 0 $((K - 1))); do
        [ -f $dir/shards/$i/metrics.yaml ] || queue eval_shard $low $ts $model $i
      done
    done
  done; done
  wait_all
  failed=""
  for r in "${runs[@]}"; do set -- $r
    dir=$B/results/$2/${3}$([ "$1" = selfmodel ] && echo _selfmodel)_s$seed
    python /workspace/run/bench/xemb/shard.py merge $dir $K || { failed="$failed ${3}/$1/$2"; continue; }
    [ "$VIDEOS" -gt 0 ] && [ "$seed" = 42 ] && queue video $1 $2 $3
  done
  wait_all
  tables
  [ -z "$failed" ] || { echo "FAILED (rerun to finish the missing shards):$failed" >&2; exit 1; } ;;
shift)
  python /workspace/run/bench/xemb/latent_shift.py --ckpt_root $HJEPA_HOME/ckpts/cube \
    --scenes ${SCENES:-300} --perturbed ${PERTURBED:-100} \
    --out $L/latent_shift.json --preview $L/latent_shift_preview.png ;;
ftdata)
  # OGBench scripted Cube expert recorded through the arm (scenario A), into the training data folder.
  python /workspace/run/bench/xemb/collect.py --arm $FT_ARM --out_dir $HJEPA_HOME --name xemb_cube_$FT_ARM \
    --episodes $EPISODES --val 100 --workers $CPUS || exit 1
  cp $HJEPA_HOME/xemb_cube_${FT_ARM}_report.json $L/ ;;
finetune)
  # The released H-JEPA 3-level, trained further on that data with main_hjepa.py of the authors.
  seed=${1:-42}
  nvidia-smi --query-gpu=name,memory.total --format=csv || true
  cp /workspace/run/bench/xemb/config/train/*.yaml $O/repo/h_jepa/config/train/
  extra=""
  [ "$FT_SMOKE" = 1 ] && extra="trainer.max_epochs=1 ++trainer.limit_train_batches=20 ++trainer.limit_val_batches=2 subdir=xemb_smoke/ft_$FT_ARM num_workers=4"
  XEMB_INIT_CKPT=$HJEPA_HOME/ckpts/cube/cube_hjepa_l3/seed$seed/cube_hjepa_l3_object.ckpt \
    python /workspace/run/bench/xemb/finetune.py --config-name cube_hjepa_l3_ft_$FT_ARM seed=$seed $extra || exit 1
  out=$HJEPA_HOME/ckpts/cube/cube_hjepa_l3_ft_$FT_ARM/seed$seed
  [ "$FT_SMOKE" = 1 ] && out=$HJEPA_HOME/ckpts/xemb_smoke/ft_$FT_ARM
  ls -la $out ;;
selfmodel)
  # Each arm babbles and fits its own body model; then the scripted expert drives every arm through it.
  mkdir -p $B/selfmodel
  for arm in $ARMS; do
    python /workspace/run/bench/xemb/selfmodel.py --arm $arm --out $B/selfmodel/selfmodel_$arm.npz || exit 1
    cp $B/selfmodel/selfmodel_$arm.json $L/
  done
  pids=()
  for f in $B/xemb_*_*.pt; do ts=$(basename $f .pt); arm=${ts##*_}
    rm -rf $B/results/$ts/oracle_selfmodel
    python /workspace/run/bench/harness.py --arm $arm --low_level selfmodel --tasks $f --policy oracle \
      --budget $(budget $ts) --video 2 --out $B/results/$ts/oracle_selfmodel > $L/refs_${ts}_oracle_selfmodel.log 2>&1 & pids+=($!)
    while [ $(jobs -rp | wc -l) -ge $CPUS ]; do sleep 5; done
  done
  failed=0; for p in "${pids[@]}"; do wait $p || failed=1; done
  for f in $B/xemb_*_*.pt; do ts=$(basename $f .pt)
    echo "$ts expert through the body model: $(tail -n1 $L/refs_${ts}_oracle_selfmodel.log | cut -c1-160)"
  done
  tables; exit $failed ;;
*) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
'
