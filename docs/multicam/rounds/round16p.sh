#!/bin/bash
# Two-machine pilot round 16p (mc16 -> mc17p), the Mac mini's half. The plan: the Claude Doc "KeiSim 学習の 2 台分担
# プラン" (12-08); helpers and set-up: tools/twopc/README.md. Topic: on Nishi-Oi, Mc v0.13.0 (mc16) drives a one-way
# residential road whose white edge lines are taken away (tools/lat_offset.py --res_edge none) as the left half of a
# two-way road, +1.08 m from the lane centre; with the lines +0.13 m, one-way streets +0.31 m (KeiSim, 60 routes,
# 12-07). Mc's data has no one-way roads at all. Nishi-Oi is an evaluation town, so the data comes from the box west
# of it (osm_tky_w), drawn by KeiSim with the residential roads' edge lines taken away (collect.py --res_edge none)
# and as the town is.
# The Mac collects and runs the KeiSim evaluation on MPS (bench/run_script.py, KEI_DEVICE=mps); the RTX 3060 PC
# (ssh kei3060) trains and runs the KeiView suites and curve courses (round16p_gpu.sh, started from here).
# 0. checks: same commit on both machines; mc16's training checkpoint (the 3060 PC's runs/keipilot_mc16/last.pt,
#    the weights of the 1.08 m) copied here; the training box has one-way roads without edge lines under
#    --res_edge none (tools/twopc/town_check.py, MIN_KM); its OSM cache to the 3060 PC; start round16p_gpu.sh there
# 1. data (Mac, KeiSim): without the residential edge lines expert 10k and mc16's DAgger 15k (the expert takes over
#    where mc16 keeps left: the labels that pull it back to the centre), as the town is mc16's DAgger 10k
# 2. push the sets (data/NAME/.done last); the 3060 PC trains mc17p = mc16 + the new sets (weight 2), 4 x 200k
# 3. baseline, once: mc16 on round 15's KeiSim suites on this Mac (runs/eval/mac/; the 3060 PC's results are not
#    compared with these) and the lateral offset on Nishi-Oi, 60 routes, with and without the residential edge
#    lines (tools/lat_offset.py, PR #110, into runs/eval/mac/lat/)
# 4. pull mc17p (DONE: sha256 of last.pt), the same evaluation of mc17p
# 5. wait for the 3060 PC's half, fetch its wall times, report the times (tools/twopc/times_report.py) and the
#    offsets of mc16 and mc17p side by side (runs/twopc/lat_r16p.txt)
# Every step skips what is already there, so the script can be run again after a stop. Markers in the log:
# R16P_CHECKS_DONE, R16P_COLLECT_DONE, R16P_PUSH_DONE, R16P_BASELINE_DONE, R16P_PULL_DONE, R16P_EVAL_MC17P_DONE,
# MC_ROUND16P_DONE.
#   MIN_KM      the least km of one-way roads without edge lines in the training box (default 0.5; Nishi-Oi 1.03)
#   WORKERS     evaluate.py's workers on this Mac (default 10, bench/BENCHMARK.md)
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--start_hold" scripts/evaluate.py && grep -q -- "--res_edge" scripts/collect.py \
    && [ -f bench/run_script.py ] && [ -f tools/lat_offset.py ] && [ -f tools/twopc/twopc.sh ] \
    || { echo "not the code of round 16p (tools/lat_offset.py: PR #110)"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r16p KEI_DEVICE=mps
W=${WORKERS:-10}
M16=runs/keipilot_mc16/last.pt          # mc16's training checkpoint, as on the 3060 PC (the init of mc17p)
M17=runs/keipilot_mc17p/last.pt
R="--rig wide_narrow"
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
BOX=osm_tky_w:35.612,139.704,35.623,139.717
mkdir -p runs/twopc runs/eval/mac/osm_sapporo runs/eval/mac/lat runs/steps/mac runs/keipilot_mc16

# ---- 0. checks
same_code || exit 1
r16=$(rsh "sha256sum $M16" | cut -d' ' -f1)
[ -n "$r16" ] || { echo "no $M16 on the 3060 PC"; exit 1; }
if [ "$(sha256 $M16 2>/dev/null | cut -d' ' -f1)" != "$r16" ]; then   # the release keipilot_mc.pt is a half-
  rsync -a "$(rpath $M16)" $M16 || exit 1                               # precision export, not this file
  [ "$(sha256 $M16 | cut -d' ' -f1)" = "$r16" ] || { echo "$M16: the copy differs from the 3060 PC's"; exit 1; }
fi
[ -f data/osm/osm_tky_w.json ] || echo "the first run fetches osm_tky_w from Overpass (needs the internet)"
stage town_check uv run python tools/twopc/town_check.py $BOX osm_nishioi --res_edge none --min_km ${MIN_KM:-0.5} \
    | tee runs/twopc/town_check.txt
[ "${PIPESTATUS[0]}" = 0 ] || { echo "too few one-way residential roads in $BOX: move the box"; exit 1; }
rsync -a data/osm/osm_tky_w*.json "$(rpath data/osm/)" || exit 1    # the same OSM answer on both machines
remote_bg round16p_gpu "bash docs/multicam/rounds/round16p_gpu.sh" || exit 1
echo R16P_CHECKS_DONE

# ---- 1. data (the set names are also round16p_gpu.sh's SETS)
B="--osm_towns $BOX --jam_fixes 1 --ego_patience 3 --episodes_per_town 2"
G="--mode dagger --ckpt $M16 --device mps --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
NE="--res_edge none"
SETS="mc_r16p_tky_noedge_expert mc_r16p_tky_noedge_dagger_mc16 mc_r16p_tky_dagger_mc16"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py $R "$@" --out data/$n || return 1
  git rev-parse HEAD > data/$n/.done
}
collect() {
  col mc_r16p_tky_noedge_expert $B $NE --frames 10000 --workers 10 --seed 4101 || return 1
  col mc_r16p_tky_noedge_dagger_mc16 $B $NE $G --frames 15000 --workers 6 --seed 4102 || return 1
  col mc_r16p_tky_dagger_mc16 $B $G --frames 10000 --workers 6 --seed 4103
}
[ -f data/mc_r16p_tky_dagger_mc16/.done ] || stage collect collect || exit 1
echo R16P_COLLECT_DONE

# ---- 2. to the 3060 PC (it trains as soon as both sets are there)
push() { local n; for n in $SETS; do push_set data/$n || return 1; done; }
stage push push || exit 1
echo R16P_PUSH_DONE

# ---- 3., 4. KeiSim evaluation on this Mac
ks() {   # ks TAG CKPT: round 15's KeiSim suites, into runs/eval/mac/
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
}
lat() {   # lat NAME CKPT: the lateral offset on Nishi-Oi, 60 routes, as the town is and without the residential
          # roads' edge lines (the command of the 1.08 m; MPS through KEI_DEVICE), into runs/eval/mac/lat/
  local A="--agent model --ckpt $2 $L --osm_town osm_nishioi --routes 60 --workers $W" o=runs/eval/mac/lat/$1
  [ -f $o/eval.json ] || uv run python tools/lat_offset.py run $o $A || return 1
  [ -f ${o}_noedge/eval.json ] || uv run python tools/lat_offset.py run ${o}_noedge --res_edge none $A || return 1
  uv run python tools/lat_offset.py report $o ${o}_noedge --json $o.json
}
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
stage base_ks ks keipilot_mc16_$H $M16 || exit 1
stage base_lat lat mc16 $M16 || exit 1
echo R16P_BASELINE_DONE
[ -f runs/keipilot_mc17p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc17p/DONE round16p_gpu || exit 1
[ -f $M17 ] && sha256_check runs/keipilot_mc17p/DONE || stage pull pull_run runs/keipilot_mc17p || exit 1
echo R16P_PULL_DONE
stage eval_ks ks keipilot_mc17p_$H $M17 || exit 1
stage lat lat mc17p $M17 || exit 1
echo R16P_EVAL_MC17P_DONE

# ---- 5. the 3060 PC's half, the times
stage wait_gpu remote_wait round16p_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
rsync -a runs/eval/mac/ "$(rpath runs/eval/mac/)" || exit 1      # the Mac's results next to the 3060 PC's
uv run python tools/twopc/times_report.py runs/twopc/times.tsv runs/twopc/times_gpu.tsv --round r16p \
    | tee runs/twopc/times_r16p.txt
uv run python tools/lat_offset.py report runs/eval/mac/lat/mc16 runs/eval/mac/lat/mc17p runs/eval/mac/lat/mc16_noedge \
    runs/eval/mac/lat/mc17p_noedge --json runs/eval/mac/lat/mc16_mc17p.json | tee runs/twopc/lat_r16p.txt
echo MC_ROUND16P_DONE
