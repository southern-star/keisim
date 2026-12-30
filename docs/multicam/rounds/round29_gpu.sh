#!/bin/bash
# Two-machine round 29, the RTX 3060 PC's half (round29.sh on the Mac starts it over ssh once the set is here; it can
# also be started by hand). mc22p -> mc30p: the training town's pictures (docs/roadmap.md 2w).
# mc30p: mc22p's 128 sets, weights and settings (read from its last.pt) + data/training_town, which train.py --dir_share
# weighs to be a fifth of the samples; from mc22p's weights, 4 x 200k, about 50 min; runs/keipilot_mc30p/DONE (sha256 of
# last.pt). The gate is the Mac's. train.py cannot resume: a crash costs the whole training.
# Wall times: runs/twopc/times_gpu.tsv. Markers in the log: R29_TRAIN_DONE, MC_ROUND29_GPU_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--dir_share" scripts/train.py && [ -f tools/round29_gate.py ] && [ -x tools/twopc/gpu_run.sh ] \
    || { echo "not the code of round 29"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r29
M22=runs/keipilot_mc22p/last.pt         # the init, the list of sets, their weights and the settings
NEW=data/training_town SHARE=0.2
sha256sum -c runs/keipilot_mc22p/DONE || { echo "no keipilot_mc22p"; exit 1; }
[ "$(cat $NEW/.done)" = "$(git rev-parse HEAD)" ] || { echo "$NEW was not collected at $(git rev-parse HEAD)"; exit 1; }
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
mkdir -p logs/twopc runs/twopc

arg() { uv run python -c "import torch; print(' '.join(torch.load('$M22', map_location='cpu')['args']['$1']))"; }
train() {
  local D W T
  D=$(arg data) && W=$(arg dir_weight) || return 1
  ls -d $D >/dev/null || return 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible"
  $GPU uv run scripts/train.py --data $D $NEW --init $M22 --out runs/keipilot_mc30p --epochs 4 \
      --samples_per_epoch 200000 $T --dir_weight $W --dir_share $NEW=$SHARE || return 1
  uv run python tools/round29_gate.py recipe --base $M22 --new runs/keipilot_mc30p/last.pt --folder $NEW --share $SHARE || return 1
  mark_run runs/keipilot_mc30p
}
[ -f runs/keipilot_mc30p/DONE ] || stage train train || exit 1
echo R29_TRAIN_DONE
echo MC_ROUND29_GPU_DONE
