#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=00:30:00
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/post_%j.out
#SBATCH --error=logs/post_%j.err

# Tables and figures for one results directory (CPU). Runs after every eval job of a chain.
set -euo pipefail

RESULTS="${RESULTS:?set RESULTS=logs/results/<date>_<env>}"
WORK="/scratch/$USER/hjepa_work"
SIF_IMAGE="$WORK/pytorch_${HJEPA_IMAGE_TAG:-25.01-py3}.sif"
mkdir -p "$WORK/tmp"
export APPTAINER_TMPDIR="${SLURM_TMPDIR:-$WORK/tmp}"

apptainer exec --containall --env PYTHONUNBUFFERED=1 --env RESULTS="$RESULTS" \
  -B "${SLURM_SUBMIT_DIR}:/workspace/run:rw" -B "$WORK:/workspace/work:rw" -B "$WORK/tmp:/tmp:rw" \
  "$SIF_IMAGE" bash -c '
set -euo pipefail
source /workspace/work/venv/bin/activate
cd /workspace/run
python scripts/report.py --results "$RESULTS"
'
echo "Results in ${SLURM_SUBMIT_DIR}/${RESULTS}:"
find "${SLURM_SUBMIT_DIR}/${RESULTS}" -maxdepth 1 \( -name "*.png" -o -name "*.md" \) -print | sort
