#!/bin/bash
# Two-machine round 18 (mc18p -> mc19p), the Mac mini's half. Topic: right turns and setting off after a red light,
# the weak spots that round 17's evaluation left (docs/roadmap.md 2h):
#   - right turns past hidden oncoming cars (hidden_right): mc18p enters about 5.5 m deep at about 25 km/h and ends
#     up facing the oncoming car (standoffs 1 -> 4 routes, KeiSim and KeiView)
#   - the zebra past a right turn: crosswalk violations on right turns mc16 7 -> mc17p 15 -> mc18p 16 (KeiSim,
#     1484 routes without the *_signone suites; recounted 12-13: mc16 vs mc18p 4 vs 14 routes, p = 0.03); mc18p
#     drives on to the zebra at about 3 m/s while a person waits at its kerb and the expert's target is 0
#   - a car first in line at a red light that does not set off on green (unsig_kv, town 4005 episode 9000,
#     junction 21: the model reads green and its own target speed stays 0; only when it arrives on red)
# The recipes: round 14's right turns with hidden cars (--hidden_cars 1), now on routes that start before a
# signalised right turn (--via_right) with people at the zebras (--crosswalks, --crosswalk_spawn) in big-junction and suburban towns (two-lane main roads) and the frames
# where the zebra past the turn has someone on it or setting off kept (--focus_crosswalk 8); for the start after a
# red light, mc18p's DAgger in two-phase towns with the red-light frames kept (--focus_reasons red_light) and the
# stands against the expert's "go" handed to the expert after 4 s (--freeze_takeover, cruise and curve are the
# expert's reasons on green with nobody ahead). --expert_wait_back (PR #51) is not used yet: the right-turn waits of
# the earlier sets would contradict it, and train.py has no way to leave them out (docs/roadmap.md 2g A).
# The Mac collects the KeiSim sets and runs the KeiSim evaluation on MPS (bench/run_script.py, KEI_DEVICE=mps) and
# the KeiView suite long3c. The RTX 3060 PC (ssh kei3060) collects the KeiView sets, trains, runs the other KeiView
# suites and the curve courses (round18_gpu.sh, started from here).
# mc18p's results of round 17 are the baseline (same evaluation code; the Mac's KeiSim results
# runs/eval/mac/keipilot_mc18p_*, the lateral offsets runs/eval/mac/lat/mc18p*, the 3060 PC's KeiView ones
# runs/eval/keipilot_mc18p_*_keiview), so there is no baseline run, except mc18p's long3c in KeiView on this Mac if
# it is not there. Same machine only: KeiSim and long3c KeiView on the Mac, the rest on the 3060 PC.
# 0. checks: same commit on both machines, node here (KeiView), mc18p's weights here (its DONE), start
#    round18_gpu.sh there
# 1. data (Mac, KeiSim): right turns with hidden cars and people at the zebras in big-junction towns: the expert 8k,
#    mc18p's DAgger 12k; the same in suburban towns: mc18p's DAgger 8k; the start after a red light: mc18p's DAgger
#    in two-phase towns 12k
# 2. push the sets (data/NAME/.done last); the 3060 PC trains mc19p = mc18p + the new sets (weight 2), 4 x 200k
# 3. while it collects and trains: mc18p's long3c in KeiView here, if missing
# 4. pull mc19p (DONE: sha256 of last.pt); round 17's KeiSim suites, the lateral offset on Nishi-Oi, long3c in KeiView
# 5. wait for the 3060 PC's half, report the times (runs/twopc/times_r18.txt), mc18p and mc19p side by side
#    (runs/twopc/compare_r18.txt: tools/twopc/compare.py) and the offsets (runs/twopc/lat_r18.txt)
# Every step skips what is already there, so the script can be run again after a stop. Markers in the log:
# R18_CHECKS_DONE, R18_COLLECT_DONE, R18_PUSH_DONE, R18_BASELINE_DONE, R18_PULL_DONE, R18_EVAL_MC19P_DONE,
# MC_ROUND18_DONE.
#   WORKERS     evaluate.py's workers on this Mac for KeiSim (default 10, bench/BENCHMARK.md); KeiView: 3
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--start_hold" scripts/evaluate.py && grep -q -- "--via_right" scripts/collect.py \
    && grep -q -- "--focus_crosswalk" scripts/collect.py && grep -q -- "--crosswalk_spawn" scripts/collect.py \
    && [ -f bench/run_script.py ] && [ -f tools/lat_offset.py ] && [ -f tools/twopc/compare.py ] \
    || { echo "not the code of round 18"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView suite would stop (brew install node; npm ci in web/)"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r18 KEI_DEVICE=mps
W=${WORKERS:-10}
M18=runs/keipilot_mc18p/last.pt         # round 17's result, pulled then (the init of mc19p, the DAgger's driver)
M19=runs/keipilot_mc19p/last.pt
R="--rig wide_narrow"
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
mkdir -p runs/twopc runs/eval/mac/osm_sapporo runs/eval/mac/lat runs/steps/mac

# ---- 0. checks
same_code || exit 1
[ -f $M18 ] && sha256_check runs/keipilot_mc18p/DONE || { echo "no mc18p here (round 17 pulls it)"; exit 1; }
r18=$(rsh "sha256sum $M18" | cut -d' ' -f1)
[ "$(sha256 $M18 | cut -d' ' -f1)" = "$r18" ] || { echo "$M18 differs from the 3060 PC's"; exit 1; }
remote_bg round18_gpu "bash docs/multicam/rounds/round18_gpu.sh" || exit 1
echo R18_CHECKS_DONE

# ---- 1. data (the set names are also round18_gpu.sh's SETS)
TP="--town_style twophase --jam_fixes 1"
BJ="--town_style bigjunction --jam_fixes 1"      # hidden_right's towns: two-lane main roads (via_right needs them)
SU="--town_style suburban --jam_fixes 1"         # hidden_right_sub's
CW="--crosswalks 0.7 --crosswalk_spawn 1.5 --focus_crosswalk 8"
RT="--hidden_cars 1 --via_right 0.6 $CW --focus_yield 0.15 --focus_reasons yield junction_blocked crosswalk"
RT="$RT --npc_past_line 2"
RS="--hidden_cars 1 --crosswalks 0.7 --focus_yield 0.15 --focus_reasons red_light yield junction_blocked"
RS="$RS --npc_past_line 2"
G="--mode dagger --ckpt $M18 --device mps --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
SETS="mc_r18_rt_expert mc_r18_rt_dagger_mc18p mc_r18_rt_su_dagger_mc18p mc_r18_rs_dagger_mc18p"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py $R "$@" --out data/$n || return 1
  git rev-parse HEAD > data/$n/.done
}
collect() {
  col mc_r18_rt_expert $BJ $RT --frames 8000 --workers 10 --seed 4301 || return 1
  col mc_r18_rt_dagger_mc18p $BJ $RT $G --frames 12000 --workers 6 --seed 4302 || return 1
  col mc_r18_rt_su_dagger_mc18p $SU $RT $G --frames 8000 --workers 6 --seed 4303 || return 1
  col mc_r18_rs_dagger_mc18p $TP $RS $G --frames 12000 --workers 6 --seed 4304
}
[ -f data/mc_r18_rs_dagger_mc18p/.done ] || stage collect collect || exit 1
echo R18_COLLECT_DONE

# ---- 2. to the 3060 PC (it trains when these and its KeiView sets are there)
push() { local n; for n in $SETS; do push_set data/$n || return 1; done; }
stage push push || exit 1
echo R18_PUSH_DONE

# ---- 3.-4. evaluation on this Mac
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
ks() {   # ks TAG CKPT: round 16p's KeiSim suites, into runs/eval/mac/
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
kvmac() {   # kvmac TAG CKPT: the KeiView suite moved to this Mac (3 workers, as on the 3060 PC)
  local f=runs/eval/mac/$1_long3c_keiview.json
  [ -f $f ] || uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $2 $L --renderer keiview \
      --workers 3 --suite long3c --out $f
}
lat() {   # lat NAME CKPT: the lateral offset on Nishi-Oi, 60 routes, as the town is and without the residential
          # roads' edge lines (round 16p's), into runs/eval/mac/lat/
  local A="--agent model --ckpt $2 $L --osm_town osm_nishioi --routes 60 --workers $W" o=runs/eval/mac/lat/$1
  [ -f $o/eval.json ] || uv run python tools/lat_offset.py run $o $A || return 1
  [ -f ${o}_noedge/eval.json ] || uv run python tools/lat_offset.py run ${o}_noedge --res_edge none $A || return 1
  uv run python tools/lat_offset.py report $o ${o}_noedge --json $o.json
}
# mc18p's long3c in KeiView on this Mac (round 17 ran it; this only fills it in if it is missing)
stage base_kvmac kvmac keipilot_mc18p_$H $M18 || exit 1
echo R18_BASELINE_DONE
[ -f runs/keipilot_mc19p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc19p/DONE round18_gpu || exit 1
[ -f $M19 ] && sha256_check runs/keipilot_mc19p/DONE || stage pull pull_run runs/keipilot_mc19p || exit 1
echo R18_PULL_DONE
stage eval_ks ks keipilot_mc19p_$H $M19 || exit 1
stage lat lat mc19p $M19 || exit 1
stage eval_kvmac kvmac keipilot_mc19p_$H $M19 || exit 1
echo R18_EVAL_MC19P_DONE

# ---- 5. the 3060 PC's half, the reports
stage wait_gpu remote_wait round18_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
mkdir -p runs/eval/gpu    # the 3060 PC's results of mc18p and mc19p (KeiView, curves), for the table
rsync -a --prune-empty-dirs --exclude 'mac/' --exclude 'gpu/' --include '*/' --include '*mc18p_*.json' \
    --include '*mc19p_*.json' --exclude '*' "$(rpath runs/eval/)" runs/eval/gpu/ || exit 1
rsync -a runs/eval/mac/ "$(rpath runs/eval/mac/)" || exit 1      # the Mac's results next to the 3060 PC's
uv run python tools/twopc/times_report.py runs/twopc/times.tsv runs/twopc/times_gpu.tsv --round r18 \
    | tee runs/twopc/times_r18.txt
uv run python tools/twopc/compare.py keipilot_mc18p_$H keipilot_mc19p_$H --dirs runs/eval/mac runs/eval/mac/osm_sapporo \
    --dirs runs/eval/gpu runs/eval/gpu/osm_sapporo --curve runs/eval/gpu/curve mc18p mc19p | tee runs/twopc/compare_r18.txt
uv run python tools/lat_offset.py report runs/eval/mac/lat/mc18p runs/eval/mac/lat/mc19p runs/eval/mac/lat/mc18p_noedge \
    runs/eval/mac/lat/mc19p_noedge --json runs/eval/mac/lat/mc18p_mc19p.json | tee runs/twopc/lat_r18.txt
echo MC_ROUND18_DONE
