#!/bin/bash
# Two-machine round 24, the RTX 3060 PC's half (round24.sh on the Mac starts it over ssh; it can also be started by
# hand): trains mc25p from mc22p's weights on exactly mc24p's sets, weights and settings, with --give_soon 3 (the
# yield head in two parts; docs/roadmap.md 2q), 4 x 200k samples. mc24p stays as it is. No KeiView, no display needed.
# Wall times: runs/twopc/times_gpu.tsv. Markers in the log: R24_TRAIN_DONE, MC_ROUND24_GPU_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--give_soon" scripts/train.py && grep -q "def give_soon_loss" keipilot/model.py \
    && [ -x tools/twopc/gpu_run.sh ] || { echo "not the code of round 24"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r24
M22=runs/keipilot_mc22p/last.pt         # the init, as mc24p's
M24=runs/keipilot_mc24p/last.pt         # round 23's result: its list of sets and their weights
for m in keipilot_mc22p keipilot_mc24p; do sha256sum -c runs/$m/DONE || { echo "no $m"; exit 1; }; done
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
mkdir -p logs/twopc runs/twopc
arg() { uv run python -c "import torch; print(' '.join(torch.load('$M24', map_location='cpu')['args']['$1']))"; }
train() {
  local D W T
  D=$(arg data) && W=$(arg dir_weight) || return 1
  ls -d $D >/dev/null || return 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible --give_soon 3"
  $GPU uv run scripts/train.py --data $D --init $M22 --out runs/keipilot_mc25p --epochs 4 \
      --samples_per_epoch 200000 $T --dir_weight $W && mark_run runs/keipilot_mc25p
}
[ -f runs/keipilot_mc25p/DONE ] || stage train train || exit 1
echo R24_TRAIN_DONE
echo MC_ROUND24_GPU_DONE
