#!/bin/bash
# Two-machine round 28, the RTX 3060 PC's half (round28.sh on the Mac starts it over ssh; it can also be started by
# hand). mc26p -> mc29p, waiting behind parked cars right after the car ahead has passed them (docs/roadmap.md 2u).
# 1. mc28p on the 40 KeiView routes with parked cars (2.5 km and 600 m), about 1.5 h: does the ruler of the waits follow
#    the driving? The Mac decides that. Meanwhile the Mac collects
# 2. wait for the Mac's sets (data/NAME/.done), then train mc29p from mc26p's weights on mc27p's sets and weights + the
#    new ones (weight 2), 4 x 200k samples, mc27p's settings; runs/keipilot_mc29p/DONE (sha256 of last.pt)
# 3. mc29p on the same 40 KeiView routes (step logs in runs/steps/gpu/)
# The gate and the results are the Mac's. KeiView needs the desktop's display: stay logged in on the desktop.
# Every step skips what is already there. Wall times: runs/twopc/times_gpu.tsv. Markers in the log:
# R28_KV28_DONE, R28_DATA_THERE, R28_TRAIN_DONE, R28_KV29_DONE, MC_ROUND28_GPU_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--parked_late" scripts/collect.py && [ -f tools/round28_gate.py ] && [ -x tools/twopc/gpu_run.sh ] \
    || { echo "not the code of round 28"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView jobs would stop"; exit 1; }
# over ssh (bash -lc) DISPLAY and XAUTHORITY are not set
if [ -z "${DISPLAY:-}" ]; then
  eval "$(systemctl --user show-environment 2>/dev/null | grep -E '^(DISPLAY|XAUTHORITY)=' | sed 's/^/export /')"
fi
[ -n "${DISPLAY:-}" ] || { echo "no desktop display (log in on the desktop): KeiView would render in software"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r28
M26=runs/keipilot_mc26p/last.pt         # the init, as mc27p's
M27=runs/keipilot_mc27p/last.pt         # the list of sets, their weights and the settings
for m in mc26p mc27p mc28p; do sha256sum -c runs/keipilot_$m/DONE || { echo "no keipilot_$m"; exit 1; }; done
SETS="mc_r28_pk_rt_expert mc_r28_pk_tp_expert mc_r28_pk_rt_dagger_mc27p mc_r28_pk_tp_dagger_mc27p"
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
mkdir -p logs/twopc runs/twopc runs/eval runs/steps/gpu

kv_parked() {   # kv_parked NAME: KeiView's routes with parked cars, 2.5 km and 600 m (as round26_gpu.sh)
  local T=keipilot_$1_$H
  local E="$GPU uv run scripts/evaluate.py --agent model --ckpt runs/keipilot_$1/last.pt $L --renderer keiview --workers 3 --suite parked"
  [ -f runs/eval/${T}_parked_keiview.json ] || $E --step_log runs/steps/gpu/${T}_parked_keiview \
      --out runs/eval/${T}_parked_keiview.json || return 1
  [ -f runs/eval/${T}_parked_600m_keiview.json ] || $E --route_length 600 --max_steps 4000 \
      --step_log runs/steps/gpu/${T}_parked_600m_keiview --out runs/eval/${T}_parked_600m_keiview.json
}

# ---- 1. mc28p
stage kv_mc28p kv_parked mc28p || exit 1
echo R28_KV28_DONE

# ---- 2. mc29p
wait_data() {
  local n
  for n in $SETS; do
    until [ -f data/$n/.done ]; do sleep "$KEI_POLL"; done
    [ "$(cat data/$n/.done)" = "$(git rev-parse HEAD)" ] \
        || { echo "data/$n was collected at $(cat data/$n/.done), this is $(git rev-parse HEAD)"; return 1; }
  done
}
[ -f runs/keipilot_mc29p/DONE ] || stage wait_data wait_data || exit 1
echo R28_DATA_THERE
arg() { uv run python -c "import torch; print(' '.join(torch.load('$M27', map_location='cpu')['args']['$1']))"; }
train() {
  local D W n T
  D=$(arg data) && W=$(arg dir_weight) || return 1
  for n in $SETS; do D="$D data/$n"; W="$W data/$n=2"; done
  ls -d $D >/dev/null || return 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible"
  $GPU uv run scripts/train.py --data $D --init $M26 --out runs/keipilot_mc29p --epochs 4 \
      --samples_per_epoch 200000 $T --dir_weight $W || return 1
  uv run python tools/round27_gate.py recipe --base $M27 --new runs/keipilot_mc29p/last.pt --differ out data dir_weight || return 1
  mark_run runs/keipilot_mc29p
}
[ -f runs/keipilot_mc29p/DONE ] || stage train train || exit 1
echo R28_TRAIN_DONE

# ---- 3. the gate's KeiView routes
stage kv_mc29p kv_parked mc29p || exit 1
echo R28_KV29_DONE
echo MC_ROUND28_GPU_DONE
