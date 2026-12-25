#!/bin/bash
# Two-machine round 26, the RTX 3060 PC's half (round26.sh on the Mac starts it over ssh; it can also be started by
# hand). mc26p -> mc27p, KeiView's parked cars and people past a turn (docs/roadmap.md 2s).
# 0. mc26p on the 20 short KeiView routes with parked cars (600 m), the gate's baseline (the 2.5 km ones are there)
# 1. KeiView sets while the Mac collects its own: parked cars, two-phase and road-types towns, the expert 12k each and
#    mc26p's DAgger 3k each (KV_E, KV_D: frames of each set; 0 leaves them out)
# 2. wait for the Mac's sets (data/NAME/.done), then train mc27p from mc26p's weights on its sets and weights + the new
#    sets (weight 2), 4 x 200k samples, mc26p's settings; runs/keipilot_mc27p/DONE (sha256 of last.pt)
# 3. mc27p on the 40 KeiView routes with parked cars (2.5 km and 600 m; step logs in runs/steps/gpu/)
# The gate and the results are the Mac's. KeiView needs the desktop's display: stay logged in on the desktop.
# Every step skips what is already there. Wall times: runs/twopc/times_gpu.tsv. Markers in the log:
# R26_KV_BASE_DONE, R26_KV_COLLECT_DONE, R26_DATA_THERE, R26_TRAIN_DONE, R26_KV_EVAL_DONE, MC_ROUND26_GPU_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--stand_parked_out" scripts/collect.py && grep -q -- "--people_plain_keep" scripts/collect.py \
    && [ -x tools/twopc/gpu_run.sh ] || { echo "not the code of round 26"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView jobs would stop"; exit 1; }
# over ssh (bash -lc) DISPLAY and XAUTHORITY are not set
if [ -z "${DISPLAY:-}" ]; then
  eval "$(systemctl --user show-environment 2>/dev/null | grep -E '^(DISPLAY|XAUTHORITY)=' | sed 's/^/export /')"
fi
[ -n "${DISPLAY:-}" ] || { echo "no desktop display (log in on the desktop): KeiView would render in software"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r26
M26=runs/keipilot_mc26p/last.pt         # the init, the KeiView DAgger's driver, the list of sets and their weights
M27=runs/keipilot_mc27p/last.pt
sha256sum -c runs/keipilot_mc26p/DONE || { echo "no keipilot_mc26p"; exit 1; }
if [ -z "${SETS:-}" ]; then
  SETS="mc_r26_cw_tp_expert mc_r26_cw_bj_expert mc_r26_cw_tp_dagger_mc26p mc_r26_cw_bj_dagger_mc26p"
  SETS="$SETS mc_r26_cw_tp_kv_expert mc_r26_cw_bj_kv_expert"
fi
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
mkdir -p logs/twopc runs/twopc runs/eval runs/steps/gpu

# ---- 0. the gate's baseline
kv_parked() {   # kv_parked NAME CKPT: KeiView's routes with parked cars, 2.5 km (as round25_eval_gpu.sh) and 600 m
  local T=keipilot_$1_$H
  local E="$GPU uv run scripts/evaluate.py --agent model --ckpt $2 $L --renderer keiview --workers 3 --suite parked"
  [ -f runs/eval/${T}_parked_keiview.json ] || $E --step_log runs/steps/gpu/${T}_parked_keiview \
      --out runs/eval/${T}_parked_keiview.json || return 1
  [ -f runs/eval/${T}_parked_600m_keiview.json ] || $E --route_length 600 --max_steps 4000 \
      --step_log runs/steps/gpu/${T}_parked_600m_keiview --out runs/eval/${T}_parked_600m_keiview.json
}
stage kv_base kv_parked mc26p $M26 || exit 1
echo R26_KV_BASE_DONE

# ---- 1. KeiView sets
KV_E=${KV_E:-12000} KV_D=${KV_D:-3000}
RT="--town_style roadtypes --jam_fixes 1"
TP="--town_style twophase --jam_fixes 1"
PK="--rig wide_narrow --expert_wait_back 2 --hidden_cars 1 --parked 8 --dart_out 0.6 --near_route 80"
PK="$PK --vehicle_spacing 22 45 --focus_yield 0.05 --focus_parked 30 --focus_reasons yield junction_blocked parked"
PK="$PK --parked_plain_keep 0.15 --stand_parked 0.6 --stand_hold 0.6 2.5"
PK="$PK --stand_parked_out 0.5"
B="--renderer keiview --episodes_per_town 3 --workers 3"
G="--mode dagger --ckpt $M26 --device cuda --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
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
  col mc_r26_pk_rt_kv_expert $KV_E $RT $PK --seed 5311 || return 1
  col mc_r26_pk_tp_kv_expert $KV_E $TP $PK --seed 5312 || return 1
  col mc_r26_pk_rt_kv_dagger_mc26p $KV_D $RT $PK $G --seed 5313 || return 1
  col mc_r26_pk_tp_kv_dagger_mc26p $KV_D $TP $PK $G --seed 5314
}
stage collect_kv collect_kv || exit 1
echo R26_KV_COLLECT_DONE

# ---- 2. mc27p
wait_data() {
  local n
  for n in $SETS; do
    until [ -f data/$n/.done ]; do sleep "$KEI_POLL"; done
    [ "$(cat data/$n/.done)" = "$(git rev-parse HEAD)" ] \
        || { echo "data/$n was collected at $(cat data/$n/.done), this is $(git rev-parse HEAD)"; return 1; }
  done
}
[ -f runs/keipilot_mc27p/DONE ] || stage wait_data wait_data || exit 1
echo R26_DATA_THERE
arg() { uv run python -c "import torch; print(' '.join(torch.load('$M26', map_location='cpu')['args']['$1']))"; }
train() {
  local D W n T
  D=$(arg data) && W=$(arg dir_weight) || return 1
  for n in $SETS $KV_SETS; do D="$D data/$n"; W="$W data/$n=2"; done
  ls -d $D >/dev/null || return 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible"
  $GPU uv run scripts/train.py --data $D --init $M26 --out runs/keipilot_mc27p --epochs 4 \
      --samples_per_epoch 200000 $T --dir_weight $W && mark_run runs/keipilot_mc27p
}
[ -f runs/keipilot_mc27p/DONE ] || stage train train || exit 1
echo R26_TRAIN_DONE

# ---- 3. the gate's KeiView routes
stage kv_gate kv_parked mc27p $M27 || exit 1
echo R26_KV_EVAL_DONE
echo MC_ROUND26_GPU_DONE
