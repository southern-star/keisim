#!/bin/bash
# Two-machine round 17 (mc17p -> mc18p), the Mac mini's half. Topic: parked cars and big junctions, the weak spots
# that round 16p's evaluation left (mc17p: KeiSim parked 8/20, KeiView parked about 0/20, KeiView bigjunction 12 -> 8;
# docs/multicam/rounds/README.md). The recipes are round 13's and 14's (parked cars: --parked 4 --dart_out 0.6 with
# focus on them; big junctions: round 14's right turns with hidden cars), now with mc17p driving the DAgger sets.
# The Mac collects the KeiSim sets and runs the KeiSim evaluation on MPS (bench/run_script.py, KEI_DEVICE=mps) and,
# after it, the KeiView suite long3c (moved here from the 3060 PC: 12-11, the Mac ran mc17p's long3c in 3249 s
# against the 3060 PC's 3978 s, both 20/20; running KeiSim and KeiView at the same time made each ~1.7x slower, so
# one after the other). The RTX 3060 PC (ssh kei3060) collects the KeiView sets, trains, runs the other KeiView
# suites and the curve courses (round17_gpu.sh, started from here).
# mc17p's results of round 16p are the baseline (the evaluation code of the model agent is the same; the Mac's
# KeiSim results runs/eval/mac/keipilot_mc17p_*, the 3060 PC's KeiView ones runs/eval/keipilot_mc17p_*_keiview),
# so there is no baseline run, except mc17p's long3c in KeiView on this Mac if it is not there yet (~1 h, while the
# 3060 PC collects and trains). Same machine only: KeiSim and long3c KeiView on the Mac, the rest on the 3060 PC.
# 0. checks: same commit on both machines, node here (KeiView), mc17p's weights here (its DONE), start
#    round17_gpu.sh there
# 1. data (Mac, KeiSim): parked cars: the expert in two-phase towns 8k, mc17p's DAgger in two-phase towns 12k and
#    road-types towns 6k; big junctions (right turns with hidden cars): the expert 8k, mc17p's DAgger 12k
# 2. push the sets (data/NAME/.done last); the 3060 PC trains mc18p = mc17p + the new sets (weight 2), 4 x 200k
# 3. while it collects and trains: mc17p's long3c in KeiView here, if missing, and mc17p's parked suite again (does
#    the rewritten evaluate.py give round 16p's result? runs/twopc/same_r17.txt)
# 4. pull mc18p (DONE: sha256 of last.pt); round 16p's KeiSim suites, the lateral offset on Nishi-Oi (that round
#    16p's fix holds), long3c in KeiView
# 5. wait for the 3060 PC's half, report the times (runs/twopc/times_r17.txt), mc17p and mc18p side by side
#    (runs/twopc/compare_r17.txt: tools/twopc/compare.py) and the offsets (runs/twopc/lat_r17.txt)
# Every step skips what is already there, so the script can be run again after a stop. Markers in the log:
# R17_CHECKS_DONE, R17_COLLECT_DONE, R17_PUSH_DONE, R17_BASELINE_DONE, R17_PULL_DONE, R17_EVAL_MC18P_DONE,
# MC_ROUND17_DONE.
#   WORKERS     evaluate.py's workers on this Mac for KeiSim (default 10, bench/BENCHMARK.md); KeiView: 3
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--start_hold" scripts/evaluate.py && grep -q -- "--focus_parked" scripts/collect.py \
    && [ -f bench/run_script.py ] && [ -f tools/lat_offset.py ] && [ -f tools/twopc/compare.py ] \
    || { echo "not the code of round 17"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView suite would stop (brew install node; npm ci in web/)"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r17 KEI_DEVICE=mps
W=${WORKERS:-10}
M17=runs/keipilot_mc17p/last.pt         # round 16p's result, pulled then (the init of mc18p, the DAgger's driver)
M18=runs/keipilot_mc18p/last.pt
R="--rig wide_narrow"
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
mkdir -p runs/twopc runs/eval/mac/osm_sapporo runs/eval/mac/lat runs/steps/mac

# ---- 0. checks
same_code || exit 1
[ -f $M17 ] && sha256_check runs/keipilot_mc17p/DONE || { echo "no mc17p here (round 16p pulls it)"; exit 1; }
r17=$(rsh "sha256sum $M17" | cut -d' ' -f1)
[ "$(sha256 $M17 | cut -d' ' -f1)" = "$r17" ] || { echo "$M17 differs from the 3060 PC's"; exit 1; }
remote_bg round17_gpu "bash docs/multicam/rounds/round17_gpu.sh" || exit 1
echo R17_CHECKS_DONE

# ---- 1. data (the set names are also round17_gpu.sh's SETS)
TP="--town_style twophase --jam_fixes 1"
RT="--town_style roadtypes --jam_fixes 1"
BJ="--town_style bigjunction --jam_fixes 1"
HC="--hidden_cars 1"
PK="--parked 4 --dart_out 0.6 --focus_yield 0.15 --focus_parked 30 --focus_reasons yield junction_blocked parked $HC"
HR="--crosswalks 0.7 --focus_yield 0.15 --focus_reasons yield junction_blocked --npc_past_line 2 $HC"
G="--mode dagger --ckpt $M17 --device mps --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
SETS="mc_r17_pk_expert mc_r17_pk_dagger_mc17p mc_r17_pk_rt_dagger_mc17p mc_r17_bj_expert mc_r17_bj_dagger_mc17p"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py $R "$@" --out data/$n || return 1
  git rev-parse HEAD > data/$n/.done
}
collect() {
  col mc_r17_pk_expert $TP $PK --frames 8000 --workers 10 --seed 4201 || return 1
  col mc_r17_pk_dagger_mc17p $TP $PK $G --frames 12000 --workers 6 --seed 4202 || return 1
  col mc_r17_pk_rt_dagger_mc17p $RT $PK $G --frames 6000 --workers 6 --seed 4203 || return 1
  col mc_r17_bj_expert $BJ $HR --frames 8000 --workers 10 --seed 4204 || return 1
  col mc_r17_bj_dagger_mc17p $BJ $HR $G --frames 12000 --workers 6 --seed 4205
}
[ -f data/mc_r17_bj_dagger_mc17p/.done ] || stage collect collect || exit 1
echo R17_COLLECT_DONE

# ---- 2. to the 3060 PC (it trains when these and its KeiView sets are there)
push() { local n; for n in $SETS; do push_set data/$n || return 1; done; }
stage push push || exit 1
echo R17_PUSH_DONE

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
# mc17p's long3c in KeiView on this Mac (12-11's solo run, if copied to this name, saves the hour)
stage base_kvmac kvmac keipilot_mc17p_$H $M17 || exit 1
same_as_r16p() {   # evaluate.py's loop was rewritten after round 16p (the Raspberry Pi's agents, PRs #111-#113,
                   # #115): mc17p's parked suite again, to see that the model agent drives as it did then (a note,
                   # not a stop)
  local o=runs/eval/mac/check_r17/keipilot_mc17p_${H}_parked.json
  mkdir -p runs/eval/mac/check_r17
  [ -f $o ] || uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $M17 $L --workers $W \
      --suite parked --out $o || return 1
  uv run python -c "import json,sys; a,b=(json.load(open(f))['summary'] for f in sys.argv[1:]); \
print('R17_SAME_AS_R16P' if (a['status'],round(a['DS'],3))==(b['status'],round(b['DS'],3)) else \
'R17_DIFFERS_FROM_R16P: mc17p parked r16p %s DS %.3f, now %s DS %.3f' % (a['status'],a['DS'],b['status'],b['DS']))" \
      runs/eval/mac/keipilot_mc17p_${H}_parked.json $o | tee runs/twopc/same_r17.txt
}
stage base_same same_as_r16p || exit 1
echo R17_BASELINE_DONE
[ -f runs/keipilot_mc18p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc18p/DONE round17_gpu || exit 1
[ -f $M18 ] && sha256_check runs/keipilot_mc18p/DONE || stage pull pull_run runs/keipilot_mc18p || exit 1
echo R17_PULL_DONE
stage eval_ks ks keipilot_mc18p_$H $M18 || exit 1
stage lat lat mc18p $M18 || exit 1
stage eval_kvmac kvmac keipilot_mc18p_$H $M18 || exit 1
echo R17_EVAL_MC18P_DONE

# ---- 5. the 3060 PC's half, the reports
stage wait_gpu remote_wait round17_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
mkdir -p runs/eval/gpu    # the 3060 PC's results of mc17p and mc18p (KeiView, curves), for the table
rsync -a --prune-empty-dirs --exclude 'mac/' --exclude 'gpu/' --include '*/' --include '*mc17p_*.json' \
    --include '*mc18p_*.json' --exclude '*' "$(rpath runs/eval/)" runs/eval/gpu/ || exit 1
rsync -a runs/eval/mac/ "$(rpath runs/eval/mac/)" || exit 1      # the Mac's results next to the 3060 PC's
uv run python tools/twopc/times_report.py runs/twopc/times.tsv runs/twopc/times_gpu.tsv --round r17 \
    | tee runs/twopc/times_r17.txt
uv run python tools/twopc/compare.py keipilot_mc17p_$H keipilot_mc18p_$H --dirs runs/eval/mac runs/eval/mac/osm_sapporo \
    --dirs runs/eval/gpu runs/eval/gpu/osm_sapporo --curve runs/eval/gpu/curve mc17p mc18p | tee runs/twopc/compare_r17.txt
uv run python tools/lat_offset.py report runs/eval/mac/lat/mc17p runs/eval/mac/lat/mc18p runs/eval/mac/lat/mc17p_noedge \
    runs/eval/mac/lat/mc18p_noedge --json runs/eval/mac/lat/mc17p_mc18p.json | tee runs/twopc/lat_r17.txt
echo MC_ROUND17_DONE
