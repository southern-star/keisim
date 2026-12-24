#!/bin/bash
# Two-machine round 25, the RTX 3060 PC's half (round25.sh on the Mac starts it over ssh; it can also be started by
# hand). mc22p -> mc26p, parked cars (docs/roadmap.md 2r).
# 0. KeiView sets while the Mac collects the KeiSim ones: mc22p's DAgger by parked cars, two-phase and road-types
#    towns, 3k each, round25.sh's recipe (KV_TP, KV_RT; 0 leaves a set out)
# 1. wait for the Mac's sets (data/NAME/.done), then train mc26p from mc22p's weights on mc24p's sets and weights + the
#    new sets (weight 2), 4 x 200k samples, mc24p's settings; runs/keipilot_mc26p/DONE (sha256 of last.pt).
# The gate and the results are the Mac's. KeiView needs the desktop's display: stay logged in on the desktop.
# Every step skips what is already there. Wall times: runs/twopc/times_gpu.tsv. Markers in the log:
# R25_KV_COLLECT_DONE, R25_DATA_THERE, R25_TRAIN_DONE, MC_ROUND25_GPU_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--stand_parked" scripts/collect.py && grep -q -- "--parked_plain_keep" scripts/collect.py \
    && [ -x tools/twopc/gpu_run.sh ] || { echo "not the code of round 25"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView jobs would stop"; exit 1; }
# over ssh (bash -lc) DISPLAY and XAUTHORITY are not set
if [ -z "${DISPLAY:-}" ]; then
  eval "$(systemctl --user show-environment 2>/dev/null | grep -E '^(DISPLAY|XAUTHORITY)=' | sed 's/^/export /')"
fi
[ -n "${DISPLAY:-}" ] || { echo "no desktop display (log in on the desktop): KeiView would render in software"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r25
M22=runs/keipilot_mc22p/last.pt         # the init, the KeiView DAgger's driver
M24=runs/keipilot_mc24p/last.pt         # round 23's result: only its list of sets and their weights
for m in keipilot_mc22p keipilot_mc24p; do sha256sum -c runs/$m/DONE || { echo "no $m"; exit 1; }; done
SETS=${SETS:-"mc_r25_pk_rt_expert mc_r25_pk_tp_expert mc_r25_pk_rt_dagger_mc22p mc_r25_pk_tp_dagger_mc22p"}
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
mkdir -p logs/twopc runs/twopc

# ---- 0. KeiView sets
KV_TP=${KV_TP:-3000} KV_RT=${KV_RT:-3000}
RT="--town_style roadtypes --jam_fixes 1"
TP="--town_style twophase --jam_fixes 1"
PK="--rig wide_narrow --expert_wait_back 2 --hidden_cars 1 --parked 8 --dart_out 0.6 --near_route 80"
PK="$PK --vehicle_spacing 22 45 --focus_yield 0.05 --focus_parked 30 --focus_reasons yield junction_blocked parked"
PK="$PK --parked_plain_keep 0.15 --stand_parked 0.6 --stand_hold 0.6 2.5"
B="--renderer keiview --episodes_per_town 3 --workers 3"
G="--mode dagger --ckpt $M22 --device cuda --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
KV_SETS=""
col() {   # col NAME FRAMES ARGS...: collect.py into data/NAME once (FRAMES 0: skipped); .done holds the commit
  local n=$1 f=$2; shift 2
  [ "$f" -gt 0 ] || return 0
  KV_SETS="$KV_SETS $n"
  [ -f data/$n/.done ] && return
  $GPU uv run scripts/collect.py $B "$@" --frames $f --out data/$n || return 1
  git rev-parse HEAD > data/$n/.done
}
collect_kv() {
  col mc_r25_pk_tp_kv_dagger_mc22p $KV_TP $TP $PK $G --seed 5211 || return 1
  col mc_r25_pk_rt_kv_dagger_mc22p $KV_RT $RT $PK $G --seed 5212
}
stage collect_kv collect_kv || exit 1
echo R25_KV_COLLECT_DONE

# ---- 1. mc26p
wait_data() {
  local n
  for n in $SETS; do
    until [ -f data/$n/.done ]; do sleep "$KEI_POLL"; done
    [ "$(cat data/$n/.done)" = "$(git rev-parse HEAD)" ] \
        || { echo "data/$n was collected at $(cat data/$n/.done), this is $(git rev-parse HEAD)"; return 1; }
  done
}
[ -f runs/keipilot_mc26p/DONE ] || stage wait_data wait_data || exit 1
echo R25_DATA_THERE
arg() { uv run python -c "import torch; print(' '.join(torch.load('$M24', map_location='cpu')['args']['$1']))"; }
train() {
  local D W n T
  D=$(arg data) && W=$(arg dir_weight) || return 1
  for n in $SETS $KV_SETS; do D="$D data/$n"; W="$W data/$n=2"; done
  ls -d $D >/dev/null || return 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible"
  $GPU uv run scripts/train.py --data $D --init $M22 --out runs/keipilot_mc26p --epochs 4 \
      --samples_per_epoch 200000 $T --dir_weight $W && mark_run runs/keipilot_mc26p
}
[ -f runs/keipilot_mc26p/DONE ] || stage train train || exit 1
echo R25_TRAIN_DONE
echo MC_ROUND25_GPU_DONE
