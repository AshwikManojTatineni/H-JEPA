#!/usr/bin/env bash
# Cross-embodiment on Torch: the released Cube H-JEPA / LeWM weights and the Cube π0.5 fine-tune, frozen,
# on a KUKA iiwa 14 and a Franka Panda in the same scene (docs/cross_embodiment.md). Run from the repo root.
# Needs ./official.sh install cube (their env, weights, official tasks); ./bench.sh tasks for the pose set;
# π0.5 needs the Cube fine-tune from ./vla.sh train.
#
#   ./xemb.sh setup            # CPU job (minutes): MuJoCo Menagerie arms at a pinned commit
#   ./xemb.sh tasks            # CPU job (<1 h): rebuild the official and pose task sets for ur5e, iiwa14, panda
#   ./xemb.sh refs             # CPU job (1-2 h): scripted expert and random actions on every arm and set
#   ./xemb.sh jepa [arm]       # GPU job per arm (default all three): LeWM and H-JEPA 3-level, both sets
#   ./xemb.sh pi05 [arm] [exp] # GPU job per arm: π0.5 (exp default small) on both sets
#   ./xemb.sh all [exp]        # setup -> tasks -> refs, and jepa + pi05 per arm after tasks
#   ./xemb.sh shift            # CPU job (~1 h): latent-shift check -> logs/xemb/latent_shift.md
#   ./xemb.sh summary          # cross-arm table -> logs/xemb/summary.md (also written after every job)
#
# Overrides: SEEDS="42" (e.g. "42 43 44")  MODELS="lewm hjepa_l3"  VIDEOS=4  TIME=hh:mm:ss  AFTER=<job id>
# Only jobs that run a model hold a GPU; the rest simulate and draw on the CPU (Torch cancels idle GPUs).

set -euo pipefail
mkdir -p logs/xemb
SUBMIT=(sbatch --job-name="hjepa_${USER}" --mail-user="${USER}@nyu.edu" --parsable)
EXPORT="ALL,VIDEOS=${VIDEOS:-4}"
ARMS_ALL="ur5e iiwa14 panda"
MODELS="${MODELS:-lewm hjepa_l3}"

submit() {  # after-job-ids(colon-separated or empty) time [sbatch options...] -- script args...
  local after=$1 time=$2; shift 2
  local dep=(); [ -n "$after" ] && dep=(--dependency="afterok:$after")
  local id; id=$("${SUBMIT[@]}" "${dep[@]}" --time="${TIME:-$time}" "$@")
  echo "${id%%;*}"
}
jepa() {  # after arm
  local after=$1 arm=$2 s n
  n=$(wc -w <<< "$MODELS")
  for s in ${SEEDS:-42}; do
    echo "  jepa $arm seed $s: job $(submit "$after" "$(printf '%02d:00:00' $(( 2 * n + 1 )))" --gres=gpu:1 \
      --cpus-per-task=10 --mem=64GB --export="$EXPORT" bench/xemb.slurm jepa "$arm" "$s" $MODELS)"
  done
}
pi05() {  # after arm exp
  local after=$1 arm=$2 exp=$3
  echo "  pi05 $arm ($exp): job $(submit "$after" 04:00:00 --gres=gpu:1 \
    --export="$EXPORT,ARM=$arm,TASKSET=xemb_official_$arm xemb_pose_$arm,BUDGET=100" bench/vla.slurm eval "$exp")"
}

case "${1:-}" in
  setup) echo "setup: job $(submit "${AFTER:-}" 00:30:00 bench/xemb.slurm setup)" ;;
  tasks) echo "tasks: job $(submit "${AFTER:-}" 02:00:00 --cpus-per-task=8 bench/xemb.slurm tasks)" ;;
  refs)  echo "refs: job $(submit "${AFTER:-}" 03:00:00 --cpus-per-task=12 --export="$EXPORT" bench/xemb.slurm refs)" ;;
  jepa)  for arm in ${2:-$ARMS_ALL}; do jepa "${AFTER:-}" "$arm"; done ;;
  pi05)  for arm in ${2:-$ARMS_ALL}; do pi05 "${AFTER:-}" "$arm" "${3:-small}"; done ;;
  all)
    S=$(submit "${AFTER:-}" 00:30:00 bench/xemb.slurm setup); echo "setup: job $S"
    T=$(submit "$S" 02:00:00 --cpus-per-task=8 bench/xemb.slurm tasks); echo "tasks: job $T"
    echo "refs: job $(submit "$T" 03:00:00 --cpus-per-task=12 --export="$EXPORT" bench/xemb.slurm refs)"
    for arm in $ARMS_ALL; do jepa "$T" "$arm"; pi05 "$T" "$arm" "${2:-small}"; done
    echo "Tables: ./xemb.sh summary (also written to logs/xemb/ after every job)" ;;
  shift) echo "shift: job $(submit "${AFTER:-}" 02:00:00 --cpus-per-task=8 --mem=32GB bench/xemb.slurm shift)" ;;
  summary) python3 bench/xemb/summary.py --out logs/xemb/summary.md ;;
  *) echo "Usage: ./xemb.sh setup | tasks | refs | jepa [arm] | pi05 [arm] [exp] | all [exp] | shift | summary   (see the header)" >&2; exit 1 ;;
esac
