#!/bin/bash
# Two-machine pilot round 16p (mc16 -> mc17p), the Mac mini's half. The plan: the Claude Doc "KeiSim 学習の 2 台分担
# プラン" (12-08); helpers and set-up: tools/twopc/README.md. Topic: Mc v0.13.0 drifts about 1.08 m left on Nishi-Oi's
# one-way roads without edge lines (0.13 m with them; 12-07, 60 routes). Nishi-Oi is an evaluation town, so the
# data comes from the box west of it (osm_tky_w). KeiSim draws edge lines on every one-way road of these towns
# (town_check.py), KeiView draws none, so the 3060 PC also collects KeiView sets there (round16p_gpu.sh).
# The Mac collects and runs the KeiSim evaluation on MPS (bench/run_script.py, KEI_DEVICE=mps); the RTX 3060 PC
# (ssh kei3060) trains and runs the KeiView suites and curve courses (round16p_gpu.sh, started from here).
# 0. checks: same commit on both machines, the mc16 weights the same on both, the training box has one-way roads
#    (tools/twopc/town_check.py, MIN_KM); its OSM cache to the 3060 PC; start round16p_gpu.sh there (it collects the
#    KeiView sets, then waits for this Mac's)
# 1. data (Mac): expert 10k and mc16's DAgger 15k on osm_tky_w (the DAgger: the expert takes over where mc16 drifts)
# 2. push the sets (data/NAME/.done last); the 3060 PC trains mc17p = mc16 + the new sets (weight 2), 4 x 200k
# 3. baseline, once: mc16 on round 15's KeiSim suites on this Mac (runs/eval/mac/; the 3060 PC's results are not
#    compared with these), Nishi-Oi 60 routes, the left drift (DRIFT_CMD)
# 4. pull mc17p (DONE: sha256 of last.pt), the same evaluation of mc17p
# 5. wait for the 3060 PC's half, fetch its wall times, report the times (tools/twopc/times_report.py)
# Every step skips what is already there, so the script can be run again after a stop. Markers in the log:
# R16P_CHECKS_DONE, R16P_COLLECT_DONE, R16P_PUSH_DONE, R16P_BASELINE_DONE, R16P_PULL_DONE, R16P_EVAL_MC17P_DONE,
# MC_ROUND16P_DONE.
#   DRIFT_CMD   the left-drift measurement (the GPU PC session's script, once it is in main), run with CKPT
#               (the weights) and OUT (a JSON to write) in its environment; unset: skipped
#   MIN_KM      the least km of one-way roads in the training box (default 0.7; Nishi-Oi has 1.41)
#   WORKERS     evaluate.py's workers on this Mac (default 10, bench/BENCHMARK.md)
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--start_hold" scripts/evaluate.py && grep -q -- "--osm_towns" scripts/collect.py \
    && [ -f bench/run_script.py ] && [ -f tools/twopc/twopc.sh ] || { echo "not the code of round 16p"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r16p KEI_DEVICE=mps
W=${WORKERS:-10}
M16=runs/keipilot_mc.pt                 # v0.13.0 = mc16 (fetched for the benchmark)
M17=runs/keipilot_mc17p/last.pt
[ -f $M16 ] || { echo "$M16 (v0.13.0) is missing"; exit 1; }
R="--rig wide_narrow"
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
BOX=osm_tky_w:35.612,139.704,35.623,139.717
mkdir -p runs/twopc runs/eval/mac/osm_sapporo runs/eval/mac/osm_nishioi runs/eval/mac/drift runs/steps/mac

# ---- 0. checks
same_code || exit 1
h16=$(sha256 $M16 | cut -d' ' -f1)
r16=$(rsh 'f=runs/keipilot_mc16/last.pt; [ -f $f ] || f=runs/keipilot_mc.pt; sha256sum $f' | cut -d' ' -f1)
[ "$h16" = "$r16" ] || { echo "mc16 differs: here $h16, on the 3060 PC $r16"; exit 1; }
[ -f data/osm/osm_tky_w.json ] || echo "the first run fetches osm_tky_w from Overpass (needs the internet)"
stage town_check uv run python tools/twopc/town_check.py $BOX osm_nishioi --min_km ${MIN_KM:-0.7} \
    | tee runs/twopc/town_check.txt
[ "${PIPESTATUS[0]}" = 0 ] || { echo "too few one-way roads in $BOX: move the box"; exit 1; }
rsync -a data/osm/osm_tky_w*.json "$(rpath data/osm/)" || exit 1    # the same OSM answer on both machines
remote_bg round16p_gpu "bash docs/multicam/rounds/round16p_gpu.sh" || exit 1
echo R16P_CHECKS_DONE

# ---- 1. data
B="--osm_towns $BOX --jam_fixes 1 --ego_patience 3 --episodes_per_town 2"
G="--mode dagger --ckpt $M16 --device mps --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py $R "$@" --out data/$n || return 1
  git rev-parse HEAD > data/$n/.done
}
collect() {
  col mc_r16p_tky_expert $B --frames 10000 --workers 10 --seed 4101 || return 1
  col mc_r16p_tky_dagger_mc16 $B $G --frames 15000 --workers 6 --seed 4102
}
[ -f data/mc_r16p_tky_dagger_mc16/.done ] || stage collect collect || exit 1
echo R16P_COLLECT_DONE

# ---- 2. to the 3060 PC (it trains as soon as both sets are there)
push() { push_set data/mc_r16p_tky_expert && push_set data/mc_r16p_tky_dagger_mc16; }
stage push push || exit 1
echo R16P_PUSH_DONE

# ---- 3., 4. KeiSim evaluation on this Mac
ks() {   # ks TAG CKPT: round 15's KeiSim suites, Nishi-Oi and the left drift, into runs/eval/mac/
  local TAG=$1 C=$2 o=runs/eval/mac/$1 a e f s
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $C $L --workers $W"
  ev() { local n=$1; shift; [ -f ${o}_$n.json ] || $E "$@" --out ${o}_$n.json; }
  ev unsig --suite unsig && ev unsig_sub --suite unsig_sub || return 1
  for s in test long3c; do   # C2: no signal heads drawn
    ev ${s}_signone --suite $s --signal_heads none --step_log runs/steps/mac/${TAG}_${s}_signone || return 1
  done
  for s in crosswalks_bk8 crosswalks_sub_bk8 bigjunction_bk8; do
    ev ${s}x --suite $s --bike_two_stage 1 --bike_overtake 1 --bike_ego_sides 1 || return 1
  done
  SWE="--sidewalk_bikes 12 --bike_visible 1 --bike_ego_sides 1"
  for s in crosswalks bigjunction; do ev ${s}_sw12 --suite $s $SWE || return 1; done
  f=runs/eval/mac/osm_sapporo/${TAG}_600m_sw12
  [ -f $f.json ] || $E --osm_town osm_sapporo --routes 30 --route_length 600 --max_steps 4000 $SWE --out $f.json \
      || return 1
  for s in hidden_right hidden_right_sub arrows parked crosswalks crosswalks_sub bigjunction crosswalks_bk8 \
           crosswalks_sub_bk8 bigjunction_bk8 ramp_routes ramps suburban test test2 train long long2; do
    ev $s --suite $s || return 1
  done
  ev parked_600m --suite parked --route_length 600 --max_steps 4000 || return 1
  for a in long3c long3d long3e long3f; do ev $a --suite $a && ev ${a}_dense --suite $a --dense || return 1; done
  for s in ramp_routes suburban long long2; do ev ${s}_dense --suite $s --dense || return 1; done
  ev test_dense --suite test --dense --max_steps 6000 || return 1
  for e in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500; do
    f=runs/eval/mac/osm_sapporo/${TAG}$([ $e = 100 ] || echo _ep$e)_pat3
    [ -f $f.json ] || $E --osm_town osm_sapporo --routes 20 --episode0 $e --ego_patience 3 --out $f.json || return 1
  done
  for e in 100 200 300; do   # Nishi-Oi, 60 routes (the left drift's town)
    f=runs/eval/mac/osm_nishioi/${TAG}_ep${e}_pat3
    [ -f $f.json ] || $E --osm_town osm_nishioi --routes 20 --episode0 $e --ego_patience 3 --out $f.json || return 1
  done
}
drift() {   # drift NAME CKPT: the left drift with DRIFT_CMD (skipped while there is none)
  [ -n "$DRIFT_CMD" ] || { echo "DRIFT_CMD unset: no left-drift measurement"; return 0; }
  [ -f runs/eval/mac/drift/$1.json ] || CKPT=$2 OUT=runs/eval/mac/drift/$1.json bash -c "$DRIFT_CMD"
}
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
stage base_ks ks keipilot_mc16_$H $M16 || exit 1
stage base_drift drift mc16 $M16 || exit 1
echo R16P_BASELINE_DONE
[ -f runs/keipilot_mc17p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc17p/DONE round16p_gpu || exit 1
[ -f $M17 ] && sha256_check runs/keipilot_mc17p/DONE || stage pull pull_run runs/keipilot_mc17p || exit 1
echo R16P_PULL_DONE
stage eval_ks ks keipilot_mc17p_$H $M17 || exit 1
stage drift drift mc17p $M17 || exit 1
echo R16P_EVAL_MC17P_DONE

# ---- 5. the 3060 PC's half, the times
stage wait_gpu remote_wait round16p_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
rsync -a runs/eval/mac/ "$(rpath runs/eval/mac/)" || exit 1      # the Mac's results next to the 3060 PC's
uv run python tools/twopc/times_report.py runs/twopc/times.tsv runs/twopc/times_gpu.tsv --round r16p \
    | tee runs/twopc/times_r16p.txt
echo MC_ROUND16P_DONE
