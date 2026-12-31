#!/bin/bash
# Two-machine round 31, the RTX 3060 PC's half (round31.sh on the Mac starts it over ssh; it can also be started by hand).
# mc30p -> mc32p: at red, stop as long as the car can before the junction's entry (docs/red_stop_round.md).
# mc32p: mc30p's 129 sets, weights and settings (read from its last.pt) but for train.py --red_rule entry and the
# training town at a tenth of the samples (a fifth before); from mc30p's weights, 4 x 200k, about 50 min;
# runs/keipilot_mc32p/DONE (sha256 of last.pt). The gate is the Mac's. train.py cannot resume: a crash costs the whole
# training. Wall times: runs/twopc/times_gpu.tsv. Markers in the log: R31_TRAIN_DONE, MC_ROUND31_GPU_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--red_rule" scripts/train.py && [ -f tools/round31_gate.py ] && [ -x tools/twopc/gpu_run.sh ] \
    || { echo "not the code of round 31"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r31
M30=runs/keipilot_mc30p/last.pt         # the init, the list of sets, their weights and the settings
TOWN=data/training_town SHARE=0.1
sha256sum -c runs/keipilot_mc30p/DONE || { echo "no keipilot_mc30p"; exit 1; }
[ -f $TOWN/.done ] || { echo "no $TOWN (round29.sh)"; exit 1; }
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
mkdir -p logs/twopc runs/twopc

arg() { uv run python -c "import torch; print(' '.join(torch.load('$M30', map_location='cpu')['args']['$1']))"; }
train() {
  local D W T
  D=$(arg data) && W=$(arg dir_weight) || return 1
  ls -d $D >/dev/null || return 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible"
  $GPU uv run scripts/train.py --data $D --init $M30 --out runs/keipilot_mc32p --epochs 4 \
      --samples_per_epoch 200000 $T --dir_weight $W --dir_share $TOWN=$SHARE --red_rule entry || return 1
  uv run python tools/round31_gate.py recipe --base $M30 --new runs/keipilot_mc32p/last.pt --folder $TOWN --share $SHARE || return 1
  mark_run runs/keipilot_mc32p
}
[ -f runs/keipilot_mc32p/DONE ] || stage train train || exit 1
echo R31_TRAIN_DONE
echo MC_ROUND31_GPU_DONE
