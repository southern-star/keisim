#!/bin/bash
# Two-machine round 32, the RTX 3060 PC's half (round32.sh on the Mac starts it over ssh; it can also be started by hand).
# mcavg3p -> mc33p: many more turns with people past them, driven by the model itself (docs/roadmap.md 2aa).
# 1. the turn scenes in KeiView's pictures, mcavg3p driving, two-phase then big-junction towns, while the Mac collects its own
# 2. wait for the Mac's sets (data/NAME/.done), then train mc33p from mcavg3p's weights on mc28p's 158 sets, weights and
#    settings + the four new sets at a tenth of the samples, 4 x 200k, about 55 min; runs/keipilot_mc33p/DONE (sha256 of last.pt)
# The gate is the Mac's. KeiView needs the desktop's display: stay logged in on the desktop. train.py cannot resume: a crash
# costs the whole training. Every step skips what is already there. Wall times: runs/twopc/times_gpu.tsv. Markers in the log:
# R32_KV_COLLECT_DONE, R32_DATA_THERE, R32_TRAIN_DONE, MC_ROUND32_GPU_DONE.
#   KV   frames of each KeiView set (default 8000: about 3 h 30 min for both at the pace of round 26)
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--turn_end" scripts/collect.py && [ -f tools/round32_gate.py ] && [ -x tools/twopc/gpu_run.sh ] \
    || { echo "not the code of round 32"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView jobs would stop"; exit 1; }
# over ssh (bash -lc) DISPLAY and XAUTHORITY are not set
if [ -z "${DISPLAY:-}" ]; then
  eval "$(systemctl --user show-environment 2>/dev/null | grep -E '^(DISPLAY|XAUTHORITY)=' | sed 's/^/export /')"
fi
[ -n "${DISPLAY:-}" ] || { echo "no desktop display (log in on the desktop): KeiView would render in software"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r32
B=runs/keipilot_mcavg3p/last.pt          # the init and the driver
M28=runs/keipilot_mc28p/last.pt          # the list of sets, their weights and the settings
STOPPED=runs/twopc/r32_stopped
for m in mcavg3p mc28p; do sha256sum -c runs/keipilot_$m/DONE || { echo "no keipilot_$m"; exit 1; }; done
SETS="mc_r32_ts_tp_dagger_mcavg3p mc_r32_ts_bj_dagger_mcavg3p"
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
mkdir -p logs/twopc runs/twopc

# ---- 1. KeiView's turn scenes (TS as in round32.sh)
TS="--rig wide_narrow --expert_wait_back 2 --jam_fixes 1 --hidden_cars 1 --crosswalks 0.7 --crosswalk_spawn 2.5"
TS="$TS --via_signal 1 --via_signal_left 0.5 --turn_end 8 --route_min 200 --route_max 200 --focus_yield 0.05"
TS="$TS --focus_reasons crosswalk pedestrian --people_plain_keep 0.1"
G="--mode dagger --ckpt $B --device cuda --beta_rate 0 --freeze_takeover 4"
G="$G --freeze_reasons curve cruise crossing"
KV="--renderer keiview --episodes_per_town 3 --workers 3 --frames ${KV:-8000}"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  $GPU uv run scripts/collect.py "$@" --out data/$n || return 1
  git rev-parse HEAD > data/$n/.done
}
collect_kv() {
  col mc_r32_ts_tp_kv_dagger_mcavg3p $TS $G $KV --town_style twophase --seed 5611 || return 1
  col mc_r32_ts_bj_kv_dagger_mcavg3p $TS $G $KV --town_style bigjunction --seed 5612
}
[ -f runs/keipilot_mc33p/DONE ] || stage collect_kv collect_kv || exit 1
echo R32_KV_COLLECT_DONE

# ---- 2. mc33p
wait_data() {
  local n
  for n in $SETS; do
    until [ -f data/$n/.done ]; do
      [ -f $STOPPED ] && { echo "the round ended before the training"; exit 0; }
      sleep "$KEI_POLL"
    done
    [ "$(cat data/$n/.done)" = "$(git rev-parse HEAD)" ] \
        || { echo "data/$n was collected at $(cat data/$n/.done), this is $(git rev-parse HEAD)"; return 1; }
  done
}
[ -f runs/keipilot_mc33p/DONE ] || stage wait_data wait_data || exit 1
echo R32_DATA_THERE
arg() { uv run python -c "import torch; print(' '.join(torch.load('$M28', map_location='cpu')['args']['$1']))"; }
train() {
  local D W T S n
  D=$(arg data) && W=$(arg dir_weight) || return 1
  S="data/mc_r32_ts_tp_dagger_mcavg3p=0.035 data/mc_r32_ts_bj_dagger_mcavg3p=0.035"
  S="$S data/mc_r32_ts_tp_kv_dagger_mcavg3p=0.015 data/mc_r32_ts_bj_kv_dagger_mcavg3p=0.015"
  for n in $S; do D="$D ${n%=*}"; done
  ls -d $D >/dev/null || return 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible"
  $GPU uv run scripts/train.py --data $D --init $B --out runs/keipilot_mc33p --epochs 4 \
      --samples_per_epoch 200000 $T --dir_weight $W --dir_share $S || return 1
  uv run python tools/round32_gate.py recipe --base $M28 --new runs/keipilot_mc33p/last.pt --share $S || return 1
  mark_run runs/keipilot_mc33p
}
[ -f runs/keipilot_mc33p/DONE ] || stage train train || exit 1
echo R32_TRAIN_DONE
echo MC_ROUND32_GPU_DONE
