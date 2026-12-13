#!/bin/bash

#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=03:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/official_install_%j.out
#SBATCH --error=logs/official_install_%j.err

# One-time setup (CPU) for evaluating the authors' released checkpoints with their own code
# (github.com/kevinghst/H-JEPA, MIT; weights at huggingface.co/jepa-world-models/h-jepa).
# Usage (normally through ./official.sh install): sbatch official_install.slurm <env>...
#   env = fourroom | ant | cube | pusht
# Everything goes to /scratch/$USER/hjepa_work/official:
#   repo/      their code at a pinned commit       venv/   Python 3.11 + torch 2.7.1 (their pins)
#   home/      HJEPA_HOME: ckpts/<env>/<env>_<model>/seed<seed>/{*_object.ckpt,normalizer.pt}
# The 50 evaluation tasks per env go to repo/h_jepa/assets/eval_trajs/, as their README expects.
set -euo pipefail

WORK="/scratch/$USER/hjepa_work"
OFF="$WORK/official"
SIF_IMAGE="$WORK/pytorch_${HJEPA_IMAGE_TAG:-25.01-py3}.sif"
COMMIT="${OFFICIAL_COMMIT:-3cae9e3}"   # kevinghst/H-JEPA main on 2026-12-04
ENVS="${*:-fourroom}"
[ -f "$SIF_IMAGE" ] || { echo "Missing $SIF_IMAGE; run ./install.sh first." >&2; exit 1; }

NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hjepa-official-$SLURM_JOB_ID"
mkdir -p "$OFF/home/ckpts" "$OFF/userhome" "$NODE_TMP"
trap 'rm -rf "$NODE_TMP"' EXIT
export APPTAINER_TMPDIR="$NODE_TMP"

apptainer exec --containall --env PYTHONUNBUFFERED=1 --env ENVS="$ENVS" --env COMMIT="$COMMIT" \
  -B "$OFF:/workspace/official:rw" -B "$NODE_TMP:/tmp:rw" \
  "$SIF_IMAGE" bash -c '
set -euo pipefail
O=/workspace/official
export HOME=$O/userhome UV_CACHE_DIR=$O/uv-cache UV_PYTHON_INSTALL_DIR=$O/python HF_HOME=$O/hf-cache

# 1. Their code, pinned so results do not move under us.
[ -d $O/repo/.git ] || git clone -q https://github.com/kevinghst/H-JEPA.git $O/repo
git -C $O/repo fetch -q origin
git -C $O/repo checkout -q "$COMMIT"
git -C $O/repo log --format="official code: %h %cd %s" -1

# 2. Their environment: Python 3.11 and torch 2.7.1 (cu128), installed with uv. The container
#    only provides the OS, git and the GPU driver hookup; nothing from its own Python is used.
[ -x $O/tools/bin/uv ] || { python -m venv $O/tools && $O/tools/bin/pip install -q uv "huggingface_hub[cli]>=0.34"; }
if [ ! -x $O/venv/bin/python ]; then
  $O/tools/bin/uv python install 3.11.13
  $O/tools/bin/uv venv -q --python 3.11.13 $O/venv
fi
$O/tools/bin/uv pip install -q --python $O/venv/bin/python -e "$O/repo[train,env]" \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
$O/venv/bin/python -c "import sys, torch, hydra, mujoco, stable_worldmodel; print(\"python\", sys.version.split()[0], \"torch\", torch.__version__, \"mujoco\", mujoco.__version__)"

# 3. Released checkpoints and the fixed 50 start/goal tasks for each requested env.
cd $O/repo/h_jepa
for env in $ENVS; do
  case $env in cube) tasks=ogbench ;; *) tasks=$env ;; esac
  $O/tools/bin/hf download jepa-world-models/h-jepa --local-dir $O/home/ckpts --include "$env/*" >/dev/null
  $O/tools/bin/hf download jepa-world-models/h-jepa --repo-type dataset --local-dir assets \
    --include "eval_trajs/$tasks/*" --include eval_trajs/SHA256SUMS >/dev/null
  echo "$env: $(find $O/home/ckpts/$env -name "*_object.ckpt" | wc -l) checkpoints"
done
(cd assets/eval_trajs && sha256sum -c --ignore-missing SHA256SUMS)
'
du -sh "$OFF"/{repo,venv,home} 2>/dev/null || true
echo "Setup done. Next: ./official.sh eval ${ENVS%% *}"
