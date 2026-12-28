#!/bin/bash
# Two-machine round 27, the RTX 3060 PC's half (round27.sh on the Mac starts it over ssh; it can also be started by
# hand). Does training longer help (docs/roadmap.md 2t)? No new data: both trainings start from mc26p's weights, with
# mc27p's sets, weights and settings (read from mc27p's last.pt).
# 1. mc27ps1: mc27p once more with another random seed (the same validation episodes), 4 x 200k samples, about 50 min:
#    how far the rulers move by chance. It runs first: its settings are compared with mc27p's before the long one starts
# 2. mc28p: 20 x 200k samples, about 4 h 10 min. Only the length differs from mc27p
# train.py cannot resume: a crash costs the whole training. No KeiView here, so the desktop's display does not matter.
# Every step skips what is already there. Wall times: runs/twopc/times_gpu.tsv. Markers in the log:
# R27_SEED_DONE, R27_LONG_DONE, MC_ROUND27_GPU_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q "never trained on" scripts/train.py && [ -f tools/round27_gate.py ] && [ -x tools/twopc/gpu_run.sh ] \
    || { echo "not the code of round 27"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r27
M26=runs/keipilot_mc26p/last.pt         # the init of both
M27=runs/keipilot_mc27p/last.pt         # the list of sets, their weights and the settings
for m in mc26p mc27p; do sha256sum -c runs/keipilot_$m/DONE || { echo "no keipilot_$m"; exit 1; }; done
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
mkdir -p logs/twopc runs/twopc

arg() { uv run python -c "import torch; print(' '.join(torch.load('$M27', map_location='cpu')['args']['$1']))"; }
train() {   # train NAME "WHAT MAY DIFFER FROM mc27p" ARGS...
  local n=$1 differ=$2 D W T
  shift 2
  D=$(arg data) && W=$(arg dir_weight) || return 1
  ls -d $D >/dev/null || return 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible"
  $GPU uv run scripts/train.py --data $D --init $M26 --out runs/keipilot_$n --samples_per_epoch 200000 $T "$@" \
      --dir_weight $W || return 1
  uv run python tools/round27_gate.py recipe --base $M27 --new runs/keipilot_$n/last.pt --differ out $differ || return 1
  mark_run runs/keipilot_$n
}

# ---- 1. mc27p with another seed
[ -f runs/keipilot_mc27ps1/DONE ] || stage train_seed train mc27ps1 "seed split_seed" --epochs 4 --seed 1 --split_seed 0 || exit 1
echo R27_SEED_DONE

# ---- 2. five times as long
[ -f runs/keipilot_mc28p/DONE ] || stage train_long train mc28p epochs --epochs 20 || exit 1
echo R27_LONG_DONE
echo MC_ROUND27_GPU_DONE
