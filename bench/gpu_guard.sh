# GPU-use guard for GPU jobs (source it inside the job, then call gpu_guard_start <log.csv>).
#
# Torch cancels GPU jobs whose utilization stays low (cancel below 50% on A100 / L40S / RTX 6000, 60% on
# H100 / H200, 65% on B200). This guard samples the GPU every 30 s and logs it to <log.csv>. After the
# first 10 minutes (start-up and loading are allowed to be slow), if the average over the last 30 minutes
# is below the cancel threshold plus 5 points, it stops the whole job: nothing is left holding an idle
# GPU, and the jobs here all save their progress and continue when resubmitted. GPU_GUARD=0 disables it.
gpu_guard_start() {
  [ "${GPU_GUARD:-1}" = 0 ] && return 0
  nvidia-smi -L >/dev/null 2>&1 || return 0  # CPU job: nothing to guard
  local log=$1 name min
  name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  case "$name" in *H100*|*H200*) min=65 ;; *B200*) min=70 ;; *) min=55 ;; esac
  min=${GPU_GUARD_MIN:-$min}
  echo "GPU guard: $name, stop if the 30-min average falls below $min% (log $log)"
  (
    set +e +u +o pipefail  # sampling must not die with the caller's strict mode
    samples=() t0=$(date +%s)
    while sleep ${GPU_GUARD_EVERY:-30}; do
      u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
      [ -n "$u" ] || continue
      echo "$(date +%H:%M:%S),$u" >> "$log"
      samples+=("$u"); [ ${#samples[@]} -gt 60 ] && samples=("${samples[@]:1}")
      [ $(( $(date +%s) - t0 )) -lt ${GPU_GUARD_WARMUP:-600} ] && continue
      sum=0; for s in "${samples[@]}"; do sum=$((sum + s)); done
      avg=$((sum / ${#samples[@]}))
      if [ "$avg" -lt "$min" ]; then
        echo "GPU guard: average GPU use over the last $(( ${#samples[@]} / 2 )) min is $avg% (< $min%): stopping the job so it does not hold an idle GPU; resubmit to continue" >&2
        kill -TERM 0
        exit 0
      fi
    done
  ) &
  GPU_GUARD_PID=$!
}

gpu_guard_stop() { [ -n "${GPU_GUARD_PID:-}" ] && kill "$GPU_GUARD_PID" 2>/dev/null; GPU_GUARD_PID=""; return 0; }

gpu_guard_report() {  # log: mean of all samples
  [ -f "$1" ] || return 0
  awk -F, '{s+=$2; n++} END {if (n) printf "GPU use over the job: %.0f%% average (%d samples)\n", s/n, n}' "$1"
}
