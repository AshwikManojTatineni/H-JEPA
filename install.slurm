#!/bin/bash

#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64GB
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/install_%j.out
#SBATCH --error=logs/install_%j.err

set -euo pipefail

WORK="/scratch/$USER/hjepa_work"
TAG="${HJEPA_IMAGE_TAG:-25.01-py3}"
SIF_IMAGE="$WORK/pytorch_$TAG.sif"
ENVS="fourroom $*"

export APPTAINER_CACHEDIR="$WORK/apptainer-cache"
unset SINGULARITY_CACHEDIR
NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
export APPTAINER_TMPDIR="$NODE_TMP/apptainer-$SLURM_JOB_ID"
mkdir -p "$WORK/data" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
trap 'rm -rf "$APPTAINER_TMPDIR" "$WORK"/*.sif.part' EXIT
df -h "$APPTAINER_TMPDIR" "$WORK"

# 1. PyTorch container (NGC), converted once to a SIF on scratch.
if [ ! -f "$SIF_IMAGE" ]; then
  apptainer build --mksquashfs-args "-mem 8G -processors ${SLURM_CPUS_PER_TASK:-10}" \
    "$SIF_IMAGE.part" "docker://nvcr.io/nvidia/pytorch:$TAG"
  mv "$SIF_IMAGE.part" "$SIF_IMAGE"
fi
ls -lh "$SIF_IMAGE"

# 2. A venv on scratch that sees the container's torch/numpy and adds only what is missing
#    (MuJoCo and OGBench for AntMaze and Cube). Same path inside every job: /workspace/work/venv.
# 3. Datasets into $WORK/data.
apptainer exec --containall --env PYTHONUNBUFFERED=1 --env HJEPA_DATA=/workspace/work/data \
  -B "${SLURM_SUBMIT_DIR}:/workspace/run:rw" -B "$WORK:/workspace/work:rw" -B "$APPTAINER_TMPDIR:/tmp:rw" \
  "$SIF_IMAGE" bash -c "
set -euo pipefail
cd /workspace/run
[ -x /workspace/work/venv/bin/python ] || python -m venv --system-site-packages /workspace/work/venv
source /workspace/work/venv/bin/activate
python -m pip install -q --upgrade-strategy only-if-needed pyyaml imageio matplotlib ogbench mujoco
python - <<'PY'
import torch, numpy, yaml, mujoco, ogbench
print('torch', torch.__version__, 'numpy', numpy.__version__, 'mujoco', mujoco.__version__, 'ogbench ok')
PY
for env in $ENVS; do
  python scripts/prepare_data.py --env \$env --data_dir /workspace/work/data
done
"
du -sh "$WORK"/data/* 2>/dev/null || true
echo "Setup done. Next: ./train.sh smoke"
