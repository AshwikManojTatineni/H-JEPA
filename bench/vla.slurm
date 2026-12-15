#!/bin/bash

#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH --time=24:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/vla_%j.out
#SBATCH --error=logs/vla_%j.err

# π0.5 (openpi) on the Cube pose benchmark (normally submitted through ./vla.sh), or with ROBOT=iiwa on
# the iiwa 14 pushing tasks (normally through ./iiwa.sh pi05 ...; needs ./iiwa.sh data first):
#   sbatch bench/vla.slurm setup     # CPU: openpi env, Cube training data (46 GB download), π0.5 base weights
#   sbatch bench/vla.slurm convert   # CPU: h5 -> goal-image LeRobot dataset, then normalisation stats
#   sbatch --gres=gpu:h200:1 bench/vla.slurm train <exp>          # fine-tune (resumes after requeue)
#   sbatch --gres=gpu:1 bench/vla.slurm eval <exp> [step]         # serve the checkpoint + benchmark rollouts
#   sbatch --gres=gpu:1 bench/vla.slurm smoke                     # tiny dummy model: norm stats, 50 train steps,
#                                                                 #   serve + 3 tasks (~15 min; results kept apart)
# Layout under /scratch/$USER/hjepa_work: openpi/{repo,venv,cache,lerobot,work}, data/cube_single_expert.h5,
# bench/results/<taskset>/pi05_<exp>/. Needs ./install.sh and ./official.sh install cube first.
set -euo pipefail

ROBOT="${ROBOT:-cube}"
case $ROBOT in cube) DEFAULT_TASKSET=cube_pose_v1 ;; iiwa) DEFAULT_TASKSET=iiwa_pose_v1 ;; *) echo "ROBOT=$ROBOT: cube or iiwa" >&2; exit 1 ;; esac
MODE=${1:?mode}
shift
WORK="/scratch/$USER/hjepa_work"
OFF="$WORK/official"
SIF_IMAGE="$WORK/pytorch_${HJEPA_IMAGE_TAG:-25.01-py3}.sif"
OPENPI_COMMIT="${OPENPI_COMMIT:-215abfb217dbac7d5f1273282331b9b1866c0479}"  # openpi main, 2026-08-24
[ -f "$OFF/venv/pyvenv.cfg" ] || { echo "Missing $OFF/venv; run ./official.sh install cube first." >&2; exit 1; }

NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hjepa-vla-$SLURM_JOB_ID"
mkdir -p "$NODE_TMP" "$WORK/openpi/userhome" "$WORK/data" "$WORK/bench/results" "${SLURM_SUBMIT_DIR}/logs/bench" \
  "${SLURM_SUBMIT_DIR}/logs/iiwa"
export APPTAINER_TMPDIR="$NODE_TMP"
trap 'rm -rf "$NODE_TMP"' EXIT
NV=""; nvidia-smi -L >/dev/null 2>&1 && NV="--nv" && nvidia-smi --query-gpu=name,memory.total --format=csv

# Paths inside the container must stay the same across jobs: each venv links to its interpreter there.
apptainer exec $NV --containall \
  --env PYTHONUNBUFFERED=1 --env MODE="$MODE" --env ARGS="$*" --env COMMIT="$OPENPI_COMMIT" \
  --env EPISODES="${EPISODES:-9800}" --env NORM_FRAMES="${NORM_FRAMES:-200000}" \
  --env STEPS="${STEPS:-20000}" --env BATCH="${BATCH:-64}" --env TASKSET="${TASKSET:-$DEFAULT_TASKSET}" \
  --env ROBOT="$ROBOT" --env VLA_ROBOT="$ROBOT" \
  --env BUDGET="${BUDGET:-100}" --env VIDEOS="${VIDEOS:-4}" --env JOB="${SLURM_JOB_ID}" \
  -B "$OFF:/workspace/official:rw" -B "$WORK/openpi:/workspace/openpi:rw" -B "$WORK/data:/workspace/data:rw" \
  -B "$WORK/bench:/workspace/bench:rw" -B "${SLURM_SUBMIT_DIR}:/workspace/run:rw" -B "$NODE_TMP:/tmp:rw" \
  "$SIF_IMAGE" bash -c '
set -euo pipefail
O=/workspace/official P=/workspace/openpi D=/workspace/data
UV=$O/tools/bin/uv
export HOME=$P/userhome UV_CACHE_DIR=$P/uv-cache UV_PYTHON_INSTALL_DIR=$P/python HF_HOME=$P/hf-cache
export OPENPI_DATA_HOME=$P/cache HF_LEROBOT_HOME=$P/lerobot PI05_WORK=$P/work
set -- $ARGS

openpi_py() { (cd $P/repo && PATH=$P/venv/bin:$PATH python "$@"); }

# Serve a checkpoint with openpi and run the benchmark harness against it (authors env, EGL rendering).
rollouts() {  # exp step out_dir smoke(0/1) [harness args...]
  local exp=$1 step=$2 out=$3 smoke=$4; shift 4
  local port=$((8000 + JOB % 1000)) log=/workspace/run/logs/bench/pi05_${exp}_server_$JOB.log
  HF_HUB_OFFLINE=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 openpi_py /workspace/run/bench/vla/pi05_cube.py serve \
    --exp "$exp" ${step:+--step $step} --port $port $([ "$smoke" = 1 ] && echo --smoke) > $log 2>&1 &
  local server=$!
  trap "kill $server 2>/dev/null || true" EXIT
  for i in $(seq 1 240); do  # up to 20 min to load the checkpoint
    kill -0 $server 2>/dev/null || { echo "policy server died, see $log" >&2; tail -20 $log >&2; return 1; }
    python3 -c "import socket; socket.create_connection((\"127.0.0.1\", $port), 1)" 2>/dev/null && break
    sleep 5
  done
  grep -m1 serving $log || true
  (cd $O/repo/h_jepa && PATH=$O/venv/bin:$PATH HJEPA_HOME=$O/home MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    PYTHONPATH=$O/repo:/workspace/run:$P/repo/packages/openpi-client/src \
    python /workspace/run/bench/harness.py --env $ROBOT --tasks /workspace/bench/$TASKSET.pt \
      --policy bench.policies.openpi_remote:OpenPIPolicy --policy_kwargs "{\"port\": $port}" \
      --budget "$BUDGET" --out "$out" "$@")
  kill $server 2>/dev/null || true
  wait $server 2>/dev/null || true  # port free again before a second task set starts its own server
}

case $MODE in
setup)
  # 1. openpi at a pinned commit, its locked environment (Python 3.11, JAX cuda12), and the h5 reader.
  [ -d $P/repo/.git ] || git clone -q https://github.com/Physical-Intelligence/openpi.git $P/repo
  git -C $P/repo fetch -q origin "$COMMIT" && git -C $P/repo checkout -q "$COMMIT"
  git -C $P/repo log --format="openpi: %h %cd %s" -1
  (cd $P/repo && GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT=$P/venv $UV sync --frozen -q)
  $UV pip install -q --python $P/venv/bin/python h5py hdf5plugin zstandard
  # 2. The websocket client for the benchmark harness, in the authors environment (its numpy untouched).
  $UV pip install -q --python $O/venv/bin/python websockets msgpack typing_extensions
  # 3. Cube training data: LeWM release (quentinll/lewm-cube, MIT), 10,000 episodes x 200 steps.
  if [ "$ROBOT" = cube ] && [ ! -f $D/cube_single_expert.h5 ]; then
    HF_HOME=$O/hf-cache $O/tools/bin/hf download quentinll/lewm-cube --repo-type dataset --include "*.zst" --local-dir $D >/dev/null
    $P/venv/bin/python - $D/cube_single_expert.tar.zst $D <<EOF
import sys, tarfile, zstandard
with open(sys.argv[1], "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as r:
    tarfile.open(fileobj=r, mode="r|").extractall(sys.argv[2], filter="data")
EOF
    find $D -name "cube_single_expert.h5" -not -path "$D/cube_single_expert.h5" -exec mv {} $D/ \;
    [ -f $D/cube_single_expert.h5 ] && rm -f $D/cube_single_expert.tar.zst   # 46 GB; re-downloadable
  fi
  ls -la $D
  # 4. π0.5 base weights and the PaliGemma tokenizer, so GPU jobs do not wait for downloads.
  openpi_py -c "from openpi.shared import download as d; print(d.maybe_download(\"gs://openpi-assets/checkpoints/pi05_base/params\")); print(d.maybe_download(\"gs://big_vision/paligemma_tokenizer.model\", gs={\"token\": \"anon\"}))"
  du -sh $P/venv $P/cache $D 2>/dev/null || true ;;
convert)
  if [ "$ROBOT" = iiwa ]; then  # hindsight goals over the same babbling H-JEPA trains on
    repo=iiwa_push_goal
    openpi_py /workspace/run/bench/iiwa/convert_lerobot.py --h5 $O/home/iiwa_push_babble_train.h5 \
      --repo_id local/$repo --writer_threads 8 --writer_processes 8
  else
    repo=cube_goal
    openpi_py /workspace/run/bench/convert_lerobot.py --h5 $D/cube_single_expert.h5 --repo_id local/$repo \
      --episodes "$EPISODES" --writer_threads 8 --writer_processes 8
  fi
  cp $P/lerobot/local/${repo}_report.json /workspace/run/logs/bench/lerobot_${repo}_report.json
  HF_HUB_OFFLINE=1 openpi_py /workspace/run/bench/vla/pi05_cube.py norm-stats --max_frames "$NORM_FRAMES"
  du -sh $P/lerobot/local/$repo ;;
train)
  exp=${1:?exp}
  HF_HUB_OFFLINE=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 \
    openpi_py /workspace/run/bench/vla/pi05_cube.py train --exp "$exp" --steps "$STEPS" --batch "$BATCH" ;;
eval)  # TASKSET may list several task sets; an iiwa set brings its own step budget
  exp=${1:?exp}; step=${2:-}
  name=pi05_${exp}${step:+_step$step}
  for ts in $TASKSET; do
    if [ "$ROBOT" = iiwa ]; then  # same layout as bench/iiwa.slurm
      BUDGET=$(python3 -c "import json; print(json.load(open(\"/workspace/bench/$ts.json\"))[\"eval_budget\"])")
      vids=/workspace/run/logs/iiwa/videos/$ts/$name table=/workspace/run/logs/iiwa/${ts}_summary.md
    else
      vids=/workspace/run/logs/bench/videos/$name table=/workspace/run/logs/bench/summary.md
    fi
    TASKSET=$ts rollouts "$exp" "$step" /workspace/bench/results/$ts/$name 0 --video "$VIDEOS"
    mkdir -p $vids && cp -r /workspace/bench/results/$ts/$name/videos/. $vids/
    python3 /workspace/run/bench/summary.py --root /workspace/bench/results/$ts \
      --tasks /workspace/bench/$ts.json --out $table || true
  done ;;
smoke)
  HF_HUB_OFFLINE=1 openpi_py /workspace/run/bench/vla/pi05_cube.py norm-stats --smoke --batch 8 --max_frames 2048
  rm -rf $P/work/checkpoints/pi05_${ROBOT}_smoke/smoke /workspace/bench/smoke
  HF_HUB_OFFLINE=1 openpi_py /workspace/run/bench/vla/pi05_cube.py train --smoke --exp smoke --steps 50 --batch 8
  rollouts smoke "" /workspace/bench/smoke 1 --limit 3 --video 1
  mkdir -p /workspace/run/logs/bench/videos/pi05_${ROBOT}_smoke
  cp -r /workspace/bench/smoke/videos/. /workspace/run/logs/bench/videos/pi05_${ROBOT}_smoke/
  echo "smoke OK: dataset, training, checkpoint, serving and benchmark rollouts all ran (the dummy model is untrained)" ;;
*) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
'
