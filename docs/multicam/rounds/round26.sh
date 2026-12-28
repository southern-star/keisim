#!/bin/bash
# Two-machine round 26 (mc26p -> mc27p), the Mac mini's half. Two topics (docs/roadmap.md 2s): parked cars in KeiView
# (mc26p completes 9 of the 20 KeiView routes: it stands behind them part of the way out, though the same moment drawn
# by KeiSim reads "go"), and people past a turn (it brakes late, or sets off again before they have passed).
# What changes, in the data only: 30k KeiView frames by parked cars (round25's recipe, half of the stands made on the way
# out round the cars: --stand_parked_out), 52k frames of left and right turns with people past them (--via_signal,
# --people_plain_keep, the expert late on purpose: --people_late). mc27p starts from mc26p and trains on its sets + these.
#   KEI_REMOTE_DIR=workspace/ClaudeDesktop/20261025_MultiCam bash docs/multicam/rounds/round26.sh 2>&1 | tee -a logs/round26.log
# 0. checks: same commit on both machines, mc26p and its results here, node (KeiView); start round26_gpu.sh there
# 1. data (Mac): people past a turn, two-phase and big-junction towns: the expert 12k each, mc26p's DAgger 8k each, the
#    expert in KeiView 6k each. The scenes of each set: runs/twopc/scenes_r26.txt
# 2. push the sets; the 3060 PC trains mc27p, 4 x 200k. Meanwhile the ruler: 20k frames in towns 500-899 (HOLD, never
#    in a training)
# 3. pull mc27p (DONE: sha256 of last.pt); the gate (tools/round26_gate.py; runs/twopc/gate_r26.txt, .json): KeiView's 40
#    parked routes (the 3060 PC), the ruler, 60 KeiSim zebra routes, KeiSim's 40 parked routes. All met: R26_GATE_OK,
#    else R26_GATE_STOP. The script ends here either way; no full evaluation
# 4. for the record: the held-out give-way moments, mc22p, mc26p, mc27p (runs/twopc/give_r26.txt)
# Every step skips what is already there. Markers in the log: R26_CHECKS_DONE, R26_COLLECT_DONE, R26_PUSH_DONE,
# R26_HOLD_DONE, R26_PULL_DONE, R26_GATE_OK or R26_GATE_STOP, MC_ROUND26_DONE.
#   KV_MORE     KeiView parked routes mc27p must complete beyond mc26p's, of 40 (default 7)
#   MISS_RATIO  the ruler's misses against mc26p's, at most (default 0.6)
#   CW_MAX      zebra routes with a violation, of 60, at most (default 8: mc22p 7, mc26p 17)
#   SIM_NEED    KeiSim parked routes completed, of 40 (default 30: mc26p 33)
#   WORKERS     evaluate.py's workers (default 10)
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--stand_parked_out" scripts/collect.py && grep -q -- "--people_plain_keep" scripts/collect.py \
    && [ -f tools/round26_gate.py ] && [ -f tools/people_read_report.py ] && [ -f bench/run_script.py ] \
    || { echo "not the code of round 26"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView sets would stop"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r26 KEI_DEVICE=mps
W=${WORKERS:-10}
M22=runs/keipilot_mc22p/last.pt         # v0.15.0
M26=runs/keipilot_mc26p/last.pt         # the init of mc27p, the DAgger's driver
M27=runs/keipilot_mc27p/last.pt
HO="data/ho9_gw_sapporo data/ho9_gw_nishioi"     # the give-way ruler: never in a training
HOLD="data/ho26_cw_tp data/ho26_cw_bj"           # the people ruler: never in a training
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
E26=runs/eval/mac/keipilot_mc26p_$H E27=runs/eval/mac/keipilot_mc27p_$H
K26=runs/eval/gpu/keipilot_mc26p_$H K27=runs/eval/gpu/keipilot_mc27p_$H     # the 3060 PC's KeiView results
mkdir -p runs/twopc runs/eval/gpu logs

# ---- 0. checks
same_code || exit 1
for m in keipilot_mc22p keipilot_mc26p; do sha256_check runs/$m/DONE || { echo "no $m here"; exit 1; }; done
for s in parked parked_600m crosswalks crosswalks_sw12 bigjunction; do
  [ -f ${E26}_$s.json ] || { echo "no ${E26}_$s.json (round25_eval.sh)"; exit 1; }
done
[ -f ${K26}_parked_keiview.json ] || { echo "no ${K26}_parked_keiview.json (round25_eval.sh)"; exit 1; }
remote_bg round26_gpu "bash docs/multicam/rounds/round26_gpu.sh" || exit 1
echo R26_CHECKS_DONE

# ---- 1. data (the set names are also round26_gpu.sh's SETS)
TP="--town_style twophase"
BJ="--town_style bigjunction"
CW="--rig wide_narrow --expert_wait_back 2 --jam_fixes 1 --hidden_cars 1 --crosswalks 0.7 --crosswalk_spawn 2.5"
CW="$CW --via_signal 1 --via_signal_left 0.35 --route_min 150 --route_max 240 --focus_yield 0.05"
CW="$CW --focus_reasons crosswalk pedestrian --people_plain_keep 0.1"
LATE="--people_late 0.4"
G="--mode dagger --ckpt $M26 --device mps --freeze_takeover 4 --freeze_reasons curve cruise crossing"
KV="--renderer keiview --episodes_per_town 3 --workers 3"
SETS="mc_r26_cw_tp_expert mc_r26_cw_bj_expert mc_r26_cw_tp_dagger_mc26p mc_r26_cw_bj_dagger_mc26p"
SETS="$SETS mc_r26_cw_tp_kv_expert mc_r26_cw_bj_kv_expert"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py "$@" --out data/$n > logs/$n.log 2>&1 || { tail -30 logs/$n.log; return 1; }
  git rev-parse HEAD > data/$n/.done
}
both() {   # both PID PID: wait for the two, fail if one failed
  local ra rb
  wait $1; ra=$?
  wait $2; rb=$?
  [ $ra = 0 ] && [ $rb = 0 ]
}
collect() {
  local a
  col mc_r26_cw_tp_expert $TP $CW $LATE --frames 12000 --workers 5 --seed 5301 & a=$!
  col mc_r26_cw_bj_expert $BJ $CW $LATE --frames 12000 --workers 5 --seed 5302 &
  both $a $! || return 1
  col mc_r26_cw_tp_dagger_mc26p $TP $CW $G --frames 8000 --workers 5 --seed 5303 & a=$!
  col mc_r26_cw_bj_dagger_mc26p $BJ $CW $G --frames 8000 --workers 5 --seed 5304 &
  both $a $! || return 1
  col mc_r26_cw_tp_kv_expert $TP $CW $LATE $KV --frames 6000 --seed 5305 & a=$!
  col mc_r26_cw_bj_kv_expert $BJ $CW $LATE $KV --frames 6000 --seed 5306 &
  both $a $!
}
missing() { local n; for n in $SETS; do [ -f data/$n/.done ] || return 0; done; return 1; }
if missing; then stage collect collect || exit 1; fi
for n in $SETS; do echo "== $n"; grep "^people past a turn" logs/$n.log; done | tee runs/twopc/scenes_r26.txt
echo R26_COLLECT_DONE

# ---- 2. to the 3060 PC (it trains when these and its KeiView sets are there); the ruler
push() { local n; for n in $SETS; do push_set data/$n || return 1; done; }
stage push push || exit 1
echo R26_PUSH_DONE
hold() {   # nobody crosses in the middle of a road, no displaced cameras
  local a R="$CW $LATE --ego_cross_rate 0 --virtual_prob 0 --town_lo 500 --town_hi 900 --workers 5 --frames 10000"
  col ho26_cw_tp $TP $R --seed 5391 & a=$!
  col ho26_cw_bj $BJ $R --seed 5392 &
  both $a $!
}
[ -f data/ho26_cw_tp/.done ] && [ -f data/ho26_cw_bj/.done ] || stage hold hold || exit 1
for n in ho26_cw_tp ho26_cw_bj; do echo "== $n"; grep "^people past a turn" logs/$n.log; done
echo R26_HOLD_DONE

# ---- 3. mc27p and the gate
[ -f runs/keipilot_mc27p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc27p/DONE round26_gpu || exit 1
[ -f $M27 ] && sha256_check runs/keipilot_mc27p/DONE || stage pull pull_run runs/keipilot_mc27p || exit 1
echo R26_PULL_DONE
people() {
  [ -s runs/twopc/people_r26.json ] || uv run python tools/people_read_report.py --sets $HOLD --ckpt $M22 $M26 $M27 \
      --device mps --json runs/twopc/people_r26.json > runs/twopc/people_r26.txt \
      || { rm -f runs/twopc/people_r26.json; return 1; }
  cat runs/twopc/people_r26.txt
}
routes() {
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $M27 $L --workers $W" s
  local SW="--sidewalk_bikes 12 --bike_visible 1 --bike_ego_sides 1"      # as round25_eval.sh
  [ -f ${E27}_parked_600m.json ] || $E --suite parked --route_length 600 --max_steps 4000 --out ${E27}_parked_600m.json || return 1
  for s in parked crosswalks bigjunction; do [ -f ${E27}_$s.json ] || $E --suite $s --out ${E27}_$s.json || return 1; done
  [ -f ${E27}_crosswalks_sw12.json ] || $E --suite crosswalks $SW --out ${E27}_crosswalks_sw12.json
}
stage people people || exit 1
stage gate_routes routes || exit 1
stage wait_kv remote_wait round26_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
for f in mc26p_${H}_parked_600m mc27p_${H}_parked mc27p_${H}_parked_600m; do
  rsync -a "$(rpath runs/eval/keipilot_${f}_keiview.json)" runs/eval/gpu/ || exit 1
done
uv run python tools/round26_gate.py --kv_base ${K26}_parked_keiview.json ${K26}_parked_600m_keiview.json \
    --kv_new ${K27}_parked_keiview.json ${K27}_parked_600m_keiview.json \
    --sim_base ${E26}_parked.json ${E26}_parked_600m.json --sim_new ${E27}_parked.json ${E27}_parked_600m.json \
    --cw_base ${E26}_crosswalks.json ${E26}_crosswalks_sw12.json ${E26}_bigjunction.json \
    --cw_new ${E27}_crosswalks.json ${E27}_crosswalks_sw12.json ${E27}_bigjunction.json \
    --people runs/twopc/people_r26.json --names keipilot_mc26p keipilot_mc27p --kv_more ${KV_MORE:-7} \
    --miss_ratio ${MISS_RATIO:-0.6} --cw_max ${CW_MAX:-8} --sim_need ${SIM_NEED:-30} --json runs/twopc/gate_r26.json \
    > runs/twopc/gate_r26.txt || exit 1
cat runs/twopc/gate_r26.txt
case "$(tail -1 runs/twopc/gate_r26.txt)" in
  "gate: ok "*) echo R26_GATE_OK;;
  "gate: stop "*) echo R26_GATE_STOP;;
  *) echo "no reading of runs/twopc/gate_r26.txt"; exit 1;;
esac

# ---- 4. the give-way reading, for the record
[ -s runs/twopc/give_r26.json ] || { stage give uv run python tools/give_read_report.py report --sets $HO \
    --ckpt $M22 $M26 $M27 --device mps --json runs/twopc/give_r26.json > runs/twopc/give_r26.txt \
    || { rm -f runs/twopc/give_r26.json; exit 1; }; }
cat runs/twopc/give_r26.txt
echo MC_ROUND26_DONE
