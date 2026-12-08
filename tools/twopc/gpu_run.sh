#!/bin/bash
# gpu_run.sh [options] -- COMMAND...: run a GPU job on the 3060 PC one at a time with the other KeiSim GPU jobs, when
# the GPU has room, and again after a GPU out-of-memory (train.py cannot resume, so a crash costs the whole run).
#   --tries N      attempts in all (default 6)
#   --max_used M   wait until the GPU's used memory is below M MiB before each attempt (default 6000: training
#                  at bs 48 takes about 4.5 GB of the 12 GB)
#   --wait S       seconds between the checks of the GPU's memory, and before a retry (default 60)
#   --log FILE     also keep COMMAND's output here (default: a temporary file)
# The lock is KEI_GPU_LOCK (default /tmp/keisim-gpu.lock); other GPU work can take it with
#   flock /tmp/keisim-gpu.lock COMMAND
# Exit status: COMMAND's, or 75 when every attempt ran out of GPU memory.
tries=6 max_used=6000 wait=60 log=""
while [ $# -gt 0 ]; do
  case $1 in
    --tries) tries=$2; shift 2;;
    --max_used) max_used=$2; shift 2;;
    --wait) wait=$2; shift 2;;
    --log) log=$2; shift 2;;
    --) shift; break;;
    *) echo "gpu_run.sh: unknown option $1" >&2; exit 2;;
  esac
done
[ $# -gt 0 ] || { echo "usage: gpu_run.sh [--tries N] [--max_used MiB] [--wait S] [--log FILE] -- COMMAND..." >&2; exit 2; }
lock=${KEI_GPU_LOCK:-/tmp/keisim-gpu.lock}
out=$(mktemp)          # this attempt's output
trap 'rm -f "$out"' EXIT
say() { echo "[gpu_run $(date '+%m-%d %H:%M:%S')] $*" >&2; }

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; }

for ((k = 1; k <= tries; k++)); do
  exec 9>"$lock"
  say "attempt $k/$tries: waiting for the GPU lock $lock"
  flock 9
  if command -v nvidia-smi >/dev/null; then
    while u=$(used) && [ -n "$u" ] && [ "$u" -ge "$max_used" ]; do
      say "GPU memory in use: $u MiB (>= $max_used), waiting"
      sleep "$wait"
    done
  else
    say "no nvidia-smi: not checking the GPU's memory"
  fi
  say "running: $*"
  "$@" 9>&- 2>&1 | tee "$out"
  rc=${PIPESTATUS[0]}
  exec 9>&-          # release the lock
  [ -n "$log" ] && cat "$out" >> "$log"
  [ "$rc" = 0 ] && exit 0
  if grep -qiE "out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED" "$out"; then
    say "GPU out of memory (status $rc)"
    [ $k -lt "$tries" ] && sleep "$wait"
    continue
  fi
  say "failed with status $rc (not out of memory): not retrying"
  exit "$rc"
done
say "out of GPU memory on all $tries attempts"
exit 75
