#!/usr/bin/env bash
# KUKA iiwa 14 cube pushing on Torch: H-JEPA and LeWM trained from scratch on motor babbling with the
# authors' code, against π0.5 fine-tuned on the same babbling, on the same tasks (see bench/README.md).
# Needs ./official.sh install cube (the authors' environment). π0.5 also needs ./vla.sh setup. Run from the repo root.
#
#   ./iiwa.sh data                # GPU job: robot model, babbling (10,000 + 200 episodes), both task sets,
#                                 #   scripted pusher + random actions on both (~6-10 h)
#   ./iiwa.sh train [models]      # GPU jobs, one per model and seed: the authors' training (default lewm hjepa_l3)
#   ./iiwa.sh eval [models]       # GPU jobs, one per seed and task set: their planner on the tasks
#   ./iiwa.sh pi05 convert        # CPU job: babbling -> goal-image LeRobot dataset + normalisation stats
#   ./iiwa.sh pi05 smoke          # GPU job (~15 min): the π0.5 pipeline with a tiny dummy model, after convert
#   ./iiwa.sh pi05 train [exp]    # GPU job (H200): fine-tune π0.5 (default 20k steps, batch 64; exp default run1)
#   ./iiwa.sh pi05 eval [exp] [step]  # GPU jobs: serve the checkpoint, run both task sets
#   ./iiwa.sh all                 # data -> train -> eval for H-JEPA/LeWM, and data -> convert -> smoke ->
#                                 #   train -> eval for π0.5, each job waiting for the ones it needs
#   ./iiwa.sh summary             # both tables -> logs/iiwa/iiwa_{pose,offset}_v1_summary.md
#
# Task sets: iiwa_pose_v1 (150 fixed poses, near / mid / far, 100 steps) and iiwa_offset_v1 (150 start/goal
# pairs 25 steps apart in held-out babbling, 50 steps).
# Overrides: SEEDS="42 43 44"  EPISODES=10000 (babbling)  STEPS=20000 BATCH=64 (π0.5)  TIME=hh:mm:ss
#   AFTER=<job id>  VIDEOS=4  GPU="--gres=gpu:h200:1" (π0.5 train)  TRAIN_MEM=128GB (π0.5 train)
#   MEM=64GB (H-JEPA train)

set -euo pipefail
mkdir -p logs/iiwa logs/bench
SUBMIT=(sbatch --job-name="hjepa_${USER}" --mail-user="${USER}@nyu.edu" --parsable)
EXPORT="ALL,EPISODES=${EPISODES:-10000},VIDEOS=${VIDEOS:-4}"
VLA_EXPORT="ALL,ROBOT=iiwa,STEPS=${STEPS:-20000},BATCH=${BATCH:-64},VIDEOS=${VIDEOS:-4}"
SEEDS="${SEEDS:-42 43 44}"
TASKSETS="iiwa_pose_v1 iiwa_offset_v1"
read -r -a TRAIN_GPU <<< "${GPU:---gres=gpu:h200:1}"
TRAIN_GPU+=(--mem="${TRAIN_MEM:-128GB}")

submit() {  # after-job-ids(colon-separated or empty) time [sbatch options...] -- script args...
  local after=$1 time=$2; shift 2
  local dep=(); [ -n "$after" ] && dep=(--dependency="afterok:$after")
  local id; id=$("${SUBMIT[@]}" "${dep[@]}" --time="${TIME:-$time}" "$@")
  echo "${id%%;*}"
}
budget_of() { case $1 in iiwa_pose_v1) echo 100 ;; *) echo 50 ;; esac; }

data() { submit "$1" 12:00:00 --gres=gpu:1 --export="$EXPORT" bench/iiwa.slurm data; }
train() {  # after models -> job ids
  local after=$1 ids=() m s; shift
  for m in "$@"; do for s in $SEEDS; do
    ids+=("$(submit "$after" 48:00:00 --gres=gpu:1 --mem="${MEM:-64GB}" --export="$EXPORT" bench/iiwa.slurm train "$m" "$s")")
    echo "  train $m seed $s: job ${ids[-1]}" >&2
  done; done
  local IFS=:; echo "${ids[*]}"
}
evaluate() {  # after models
  local after=$1 n s ts; shift
  n=$#
  for s in $SEEDS; do for ts in $TASKSETS; do
    local hours=$(( 2 * n + 1 )); [ "$ts" = iiwa_pose_v1 ] && hours=$(( 3 * n + 1 ))
    echo "  eval seed $s $ts: job $(submit "$after" "$(printf '%02d:00:00' $hours)" --gres=gpu:1 --cpus-per-task=10 \
      --export="$EXPORT" bench/iiwa.slurm eval "$ts" "$s" "$@") ($*)"
  done; done
}
pi05() {  # after mode [args]
  local after=$1 mode=$2; shift 2
  case $mode in
    convert) submit "$after" 24:00:00 --export="$VLA_EXPORT" bench/vla.slurm convert ;;
    smoke)   submit "$after" 01:00:00 --gres=gpu:1 --export="$VLA_EXPORT,TASKSET=iiwa_pose_v1,BUDGET=100" bench/vla.slurm smoke ;;
    train)   submit "$after" 24:00:00 "${TRAIN_GPU[@]}" --export="$VLA_EXPORT" bench/vla.slurm train "${1:-run1}" ;;
    eval)
      local ids=() ts
      for ts in $TASKSETS; do
        ids+=("$(submit "$after" 06:00:00 --gres=gpu:1 --export="$VLA_EXPORT,TASKSET=$ts,BUDGET=$(budget_of "$ts")" \
          bench/vla.slurm eval "${1:-run1}" ${2:-})")
      done
      echo "${ids[*]}" ;;
    *) echo "Usage: ./iiwa.sh pi05 convert | smoke | train [exp] | eval [exp] [step]" >&2; exit 1 ;;
  esac
}

case "${1:-}" in
  data)
    ID=$(data "${AFTER:-}")
    echo "Submitted data job $ID; previews and reports in logs/iiwa/. To queue work behind it: AFTER=$ID ./iiwa.sh train"
    ;;
  train)
    shift; echo "jobs: $(train "${AFTER:-}" ${*:-lewm hjepa_l3})"
    echo "A job that runs out of time resumes from its last checkpoint when resubmitted with the same model and seed."
    ;;
  eval)
    shift; evaluate "${AFTER:-}" ${*:-lewm hjepa_l3}
    ;;
  pi05)
    [ -n "${2:-}" ] || { echo "Usage: ./iiwa.sh pi05 convert | smoke | train [exp] | eval [exp] [step]" >&2; exit 1; }
    echo "π0.5 $2: job(s) $(pi05 "${AFTER:-}" "${@:2}")"
    ;;
  all)
    D=$(data "${AFTER:-}"); echo "data: job $D"
    for seed in $SEEDS; do  # each seed's evaluation waits only for that seed's training
      T=$(SEEDS=$seed train "$D" lewm hjepa_l3)
      SEEDS=$seed evaluate "$T" lewm hjepa_l3
    done
    C=$(pi05 "$D" convert); echo "π0.5 convert: job $C"
    K=$(pi05 "$C" smoke); echo "π0.5 smoke: job $K"
    P=$(pi05 "$K" train run1); echo "π0.5 train: job $P"
    echo "π0.5 eval: jobs $(pi05 "$P" eval run1)"
    echo "Tables: ./iiwa.sh summary (also written to logs/iiwa/ after every job)"
    ;;
  summary)
    W="/scratch/$USER/hjepa_work/bench"
    for ts in $TASKSETS; do
      [ -f "$W/$ts.json" ] && python3 bench/summary.py --root "$W/results/$ts" --tasks "$W/$ts.json" --out "logs/iiwa/${ts}_summary.md"
    done
    ;;
  *)
    echo "Usage: ./iiwa.sh data | train [models] | eval [models] | pi05 <convert|smoke|train|eval> | all | summary   (see the header)" >&2
    exit 1
    ;;
esac
