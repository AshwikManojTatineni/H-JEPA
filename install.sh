#!/usr/bin/env bash
# One-time setup on Torch: container image, Python packages and datasets (CPU job).
#   ./install.sh                 # image + packages + FourRoomDistractors data
#   ./install.sh antmaze cube    # also download and convert the OGBench datasets

mkdir -p logs
sbatch --job-name="hjepa_${USER}" --mail-user="${USER}@nyu.edu" install.slurm "$@"
