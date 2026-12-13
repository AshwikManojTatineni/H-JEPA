#!/usr/bin/env bash
# Evaluate the authors' released H-JEPA checkpoints with their own code on Torch
# (github.com/kevinghst/H-JEPA and huggingface.co/jepa-world-models/h-jepa, both MIT).
# No training: this reproduces the paper's planning numbers from its own weights.
# Needs the container from ./install.sh. Run from the repo root on a login node.
#
#   ./official.sh install [env...]     # CPU job, once: their code, Python 3.11 env, weights + tasks
#                                      #   (default fourroom; e.g. ./official.sh install fourroom ant cube)
#   ./official.sh eval [env]           # GPU jobs: all 7 models, planner matched to depth (Figure 6)
#   ./official.sh summary              # table of what has finished, next to the paper's numbers
#   ./official.sh video [env] [n]      # one GPU job: the first n tasks (default 4) as videos, per model
#                                      #   (default MODELS="lewm hjepa_l3", SEEDS=42) -> logs/official/videos/
#
# env = fourroom | antmaze (ant) | cube | pusht
# Environment overrides: SEEDS="42 43 44"  MODELS="lewm hjepa_l2 ..."  LADDER=1 (adds Tables 1/9)
#   TIME=hh:mm:ss (per job)  AFTER=<job id> (eval/video wait for that job, e.g. the install, to succeed)
# Jobs: one per seed (FourRoom, Cube, Push-T); one per seed and model on AntMaze, whose evals are long.

set -euo pipefail
mkdir -p logs
SUBMIT=(sbatch --job-name="hjepa_${USER}" --mail-user="${USER}@nyu.edu" --parsable)
[ -n "${AFTER:-}" ] && SUBMIT+=(--dependency="afterok:$AFTER")  # AFTER=<job id>: start once it succeeds
ALL_MODELS="lewm hjepa_l2 hjepa_l3 hjepa_l4 hwm_l2 hwm_l3 hwm_l4"

envname() {
  case "$1" in
    antmaze|ant) echo ant ;; fourroom|cube|pusht) echo "$1" ;;
    *) echo "Unknown environment '$1' (fourroom | antmaze | cube | pusht)" >&2; exit 1 ;;
  esac
}

# Wall-time cap per job, from the authors' per-eval caps (cube 40 min, ant 4 h 10 min, others 1 h 10 min).
job_time() {  # env n_evals
  local per
  case "$1" in cube) per=45 ;; ant) per=260 ;; *) per=75 ;; esac
  local m=$(( per * $2 )); [ "$m" -gt 2880 ] && m=2880
  printf '%02d:%02d:00' $(( m / 60 )) $(( m % 60 ))
}

n_evals() {  # models -> evals per seed
  local n=0 m
  for m in $1; do
    n=$(( n + 1 ))
    if [ "${LADDER:-0}" = 1 ]; then case $m in hjepa_l*) n=$(( n + ${m##*_l} )) ;; esac; fi
  done
  echo $n
}

case "${1:-}" in
  install)
    shift
    envs=""
    for e in "${@:-fourroom}"; do envs="$envs $(envname "$e")"; done
    ID=$("${SUBMIT[@]}" official_install.slurm $envs)
    echo "Submitted official setup ${ID%%;*} for:$envs; follow it with: tail -F logs/official_install_${ID%%;*}.out"
    echo "To queue work behind it: AFTER=${ID%%;*} ./official.sh eval|video <env>"
    ;;
  eval)
    env=$(envname "${2:-fourroom}")
    SEEDS="${SEEDS:-42 43 44}"
    MODELS="${MODELS:-$ALL_MODELS}"
    for seed in $SEEDS; do
      if [ "$env" = ant ]; then groups=$MODELS; else groups="$MODELS"; groups="${groups// /,}"; fi
      for g in $groups; do
        models="${g//,/ }"
        ID=$("${SUBMIT[@]}" --time="${TIME:-$(job_time "$env" "$(n_evals "$models")")}" \
          --export="ALL,LADDER=${LADDER:-0}" official_eval.slurm "$env" "$seed" $models)
        echo "  $env seed $seed: job ${ID%%;*} ($models)"
      done
    done
    echo "Results: ./official.sh summary (also written to logs/official/summary.md after every job)"
    ;;
  video)
    env=$(envname "${2:-fourroom}")
    tasks="${3:-4}"
    for seed in ${SEEDS:-42}; do
      ID=$("${SUBMIT[@]}" --time="${TIME:-$([ "$env" = ant ] && echo 04:00:00 || echo 02:00:00)}" --export="ALL,VIDEO_TASKS=$tasks" \
        official_eval.slurm "$env" "$seed" ${MODELS:-lewm hjepa_l3})
      echo "  $env seed $seed: video job ${ID%%;*} (${MODELS:-lewm hjepa_l3}, first $tasks tasks)"
    done
    echo "Videos: logs/official/videos/${env}_<model>_s<seed>/task_<i>_<success|fail>.mp4"
    ;;
  summary)
    python3 scripts/official_summary.py
    ;;
  *)
    echo "Usage: ./official.sh install [env...] | eval [env] | video [env] [n] | summary   (see the header of official.sh)" >&2
    exit 1
    ;;
esac
