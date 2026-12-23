#!/bin/bash
# Two-machine round 23 (mc22p -> mc24p), the Mac mini's half. Topic: many more give-way scenes (docs/roadmap.md 2q).
# The model misses the car it should give way to in scenes it has not seen (46 % of the held-out moments,
# tools/give_read_report.py), on left turns most of all: in the sets so far nobody comes there. Rounds 20-22 added
# about 60 moments each; round 22's extra weight on them did not help.
# What changes: ten times the frames of the give-way sets, with routes that start before a left turn that gives way
# (--via_left) and fewer frames of left turns with nobody coming (--left_empty_keep), at the usual car density; the
# training box west of Nishi-Oi (osm_tky_w) next to Sapporo's three; no --give_stop_share. mc24p starts from mc22p
# (v0.15.0), not from mc23p, and trains on mc23p's sets (round 22's DAgger was mc22p's) + the new ones (weight 2).
# Label version 9 (a side road's left-turning car waits) changes the real towns only: mc22p's results there were
# measured again (runs/eval/mac/label9/, runs/steps/mac/label9/), and mc24p's go next to them. On the other suites
# round 21's results of mc22p are the baseline.
# The full evaluation (about 14 h) is only run if mc24p misses at most GATE of the held-out moments.
#   KEI_REMOTE_DIR=workspace/ClaudeDesktop/20261025_MultiCam bash docs/multicam/rounds/round23.sh 2>&1 | tee -a logs/round23.log
# 0. checks: same commit on both machines, node here (KeiView), mc22p's weights and the held-out sets here, start
#    round23_gpu.sh there
# 1. data (Mac, KeiSim, all with --expert_wait_back 2): the real towns' priority crossings, the expert 60k and
#    mc22p's DAgger 120k; unsig towns, mc22p's DAgger 80k (the two DAgger sets at the same time); signalised right
#    turns in big-junction towns with people at the zebras past them, mc22p's DAgger 8k. The give-way moments of each
#    set: runs/twopc/scenes_r23.txt
# 2. push the sets (data/NAME/.done last); the 3060 PC trains mc24p, 4 x 200k
# 3. while it collects and trains: mc22p's baselines, only what is missing
# 4. pull mc24p (DONE: sha256 of last.pt); the gate: its misses on the held-out sets (runs/twopc/gate_r23.txt, .json).
#    Over GATE: both halves stop (R23_GATE_STOP). To go on all the same: the same command with GATE=1
# 5. round 22's KeiSim suites, Sapporo first, the lateral offset on Nishi-Oi, long3c in KeiView
# 6. wait for the 3060 PC's half, report the times (runs/twopc/times_r23.txt), mc22p and mc24p side by side
#    (runs/twopc/compare_r23.txt: tools/twopc/compare.py), the offsets (runs/twopc/lat_r23.txt), the light readings
#    at the line (runs/twopc/tl_r23.txt) and the hold and start delays (runs/twopc/hold_r23.txt: Sapporo's give-way
#    stops against mc22p's 29 / 107, 26 / 60 of those held for 1 s)
# Every step skips what is already there, so the script can be run again after a stop. Markers in the log:
# R23_CHECKS_DONE, R23_COLLECT_DONE, R23_PUSH_DONE, R23_BASELINE_DONE, R23_PULL_DONE, R23_GATE_OK or R23_GATE_STOP,
# R23_EVAL_MC24P_DONE, MC_ROUND23_DONE.
#   GATE        the largest share of missed moments that goes on to the evaluation (default 0.31)
#   WORKERS     evaluate.py's workers on this Mac for KeiSim (default 10, bench/BENCHMARK.md); KeiView: 3
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--start_hold" scripts/evaluate.py && grep -q -- "--via_right" scripts/collect.py \
    && grep -q -- "--stopped_keep" scripts/collect.py && grep -q -- "--step_log" scripts/evaluate.py \
    && [ -f bench/run_script.py ] && [ -f tools/lat_offset.py ] && [ -f tools/twopc/compare.py ] \
    && grep -q -- "--focus_priority" scripts/collect.py && grep -q -- "--focus_crosswalk" scripts/collect.py \
    && [ -f tools/tl_stand_report.py ] && [ -f tools/hold_delay_report.py ] \
    && grep -q -- "--expert_wait_back" scripts/collect.py && grep -q -- "--ped_turn_back" scripts/evaluate.py \
    && grep -q "def relabel_wait_back" keipilot/data.py && grep -q -- "--via_left" scripts/collect.py \
    && grep -q -- "--left_empty_keep" scripts/collect.py && grep -q "side_left_waits" keisim/config.py \
    && grep -q "def run_count" tools/give_read_report.py && grep -q "def give_stops" tools/hold_delay_report.py \
    || { echo "not the code of round 23"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView suite would stop (brew install node; npm ci in web/)"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r23 KEI_DEVICE=mps
W=${WORKERS:-10}
M22=runs/keipilot_mc22p/last.pt         # round 21's result, pulled then (the init of mc24p, the DAgger's driver)
M24=runs/keipilot_mc24p/last.pt
GATE=${GATE:-0.31}
HO="data/ho9_gw_sapporo data/ho9_gw_nishioi"     # the held-out sets: never in a training
R="--rig wide_narrow"
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
STL="hidden_right long3c bigjunction test2"     # the KeiSim suites with step logs (runs/steps/mac/TAG_SUITE)
O9=runs/eval/mac/label9 S9=runs/steps/mac/label9       # the real towns' results under label version 9
mkdir -p runs/twopc $O9/osm_sapporo $O9/lat runs/eval/mac/steplog runs/steps/mac $S9

# ---- 0. checks
same_code || exit 1
[ -f $M22 ] && sha256_check runs/keipilot_mc22p/DONE || { echo "no mc22p here (round 21 pulls it)"; exit 1; }
for d in $HO; do ls $d/*.npz >/dev/null 2>&1 || { echo "no $d here (the gate's held-out sets)"; exit 1; }; done
r22=$(rsh "sha256sum $M22" | cut -d' ' -f1)
[ "$(sha256 $M22 | cut -d' ' -f1)" = "$r22" ] || { echo "$M22 differs from the 3060 PC's"; exit 1; }
rsh "rm -f runs/keipilot_mc24p/GATE" || exit 1    # an old "stop" would end that half before the gate below is read again
remote_bg round23_gpu "bash docs/multicam/rounds/round23_gpu.sh" || exit 1
echo R23_CHECKS_DONE

# ---- 1. data (the set names are also round23_gpu.sh's SETS); every set waits 2 m back (roadmap 2n), as in round 22.
# Seeds 4801 and 4802 are the held-out sets'
WB="--expert_wait_back 2"
OSM="--osm_towns osm_sapporo_n osm_sapporo_e osm_sapporo_s osm_tky_w:35.612,139.704,35.623,139.717"
OSM="$OSM --jam_fixes 1 --ego_patience 3 --episodes_per_town 2 --via_left 0.5 --left_empty_keep 0.25"
UN="--town_style unsig --jam_fixes 1 --via_left 0.3 --left_empty_keep 0.7"
BJ="--town_style bigjunction --jam_fixes 1 --via_right 0.8"   # hidden_right's towns, signalised right turns
# priority crossings (round 15's): frames from 40 m before a crossing without lights to its end, the give-way reasons
PR="--hidden_cars 1 --focus_yield 0.3 --focus_priority 40 --focus_reasons yield crossing stop_sign junction_blocked"
# the zebra past a right turn after a red wait (round 18's people at the zebras, round 19's red-light focus)
CW="--hidden_cars 1 --crosswalks 0.7 --crosswalk_spawn 1.5 --focus_crosswalk 8 --focus_yield 0.15"
CW="$CW --focus_reasons red_light crosswalk pedestrian yield junction_blocked --npc_past_line 2"
G="$WB --mode dagger --ckpt $M22 --device mps --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
SETS="mc_r23_gw_osm_expert mc_r23_gw_osm_dagger_mc22p mc_r23_gw_un_dagger_mc22p mc_r23_cw_dagger_mc22p"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py $R "$@" --out data/$n || return 1
  git rev-parse HEAD > data/$n/.done
}
collect() {
  local a b ra rb
  col mc_r23_gw_osm_expert $OSM $PR $WB --frames 60000 --workers 10 --seed 4901 || return 1
  col mc_r23_gw_osm_dagger_mc22p $OSM $PR $G --frames 120000 --workers 5 --seed 4902 & a=$!
  col mc_r23_gw_un_dagger_mc22p $UN $PR $G --frames 80000 --workers 5 --seed 4903 & b=$!
  wait $a; ra=$?
  wait $b; rb=$?
  [ $ra = 0 ] && [ $rb = 0 ] || return 1
  col mc_r23_cw_dagger_mc22p $BJ $CW $G --frames 8000 --workers 6 --seed 4904
}
missing() { local n; for n in $SETS; do [ -f data/$n/.done ] || return 0; done; return 1; }
if missing; then stage collect collect || exit 1; fi
[ -s runs/twopc/scenes_r23.txt ] || uv run python tools/give_read_report.py count $(printf 'data/%s ' $SETS) \
    | tee runs/twopc/scenes_r23.txt
echo R23_COLLECT_DONE

# ---- 2. to the 3060 PC (it trains when these and its KeiView sets are there)
push() { local n; for n in $SETS; do push_set data/$n || return 1; done; }
stage push push || exit 1
echo R23_PUSH_DONE

# ---- 3.-5. evaluation on this Mac
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
SWE="--sidewalk_bikes 12 --bike_visible 1 --bike_ego_sides 1"
sap() {   # sap TAG CKPT: Sapporo, 300 routes with step logs and 30 long ones with sidewalk bicycles, into label9/
  local TAG=$1 C=$2 e f
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $C $L --workers $W"
  for e in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500; do
    f=$O9/osm_sapporo/${TAG}$([ $e = 100 ] || echo _ep$e)_pat3
    [ -f $f.json ] || $E --osm_town osm_sapporo --routes 20 --episode0 $e --ego_patience 3 \
        --step_log $S9/${TAG}_sapporo --out $f.json || return 1
  done
  f=$O9/osm_sapporo/${TAG}_600m_sw12
  [ -f $f.json ] || $E --osm_town osm_sapporo --routes 30 --route_length 600 --max_steps 4000 $SWE --out $f.json
}
ks() {   # ks TAG CKPT: round 16p's KeiSim suites, into runs/eval/mac/ (the $STL suites with step logs)
  local TAG=$1 C=$2 o=runs/eval/mac/$1 a s
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $C $L --workers $W"
  ev() { local n=$1 sl; shift; case " $STL " in *" $n "*) sl="--step_log runs/steps/mac/${TAG}_$n";; esac
         [ -f ${o}_$n.json ] || $E "$@" $sl --out ${o}_$n.json; }
  ev unsig --suite unsig && ev unsig_sub --suite unsig_sub || return 1
  for s in test long3c; do   # C2: no signal heads drawn
    ev ${s}_signone --suite $s --signal_heads none --step_log runs/steps/mac/${TAG}_${s}_signone || return 1
  done
  for s in crosswalks_bk8 crosswalks_sub_bk8 bigjunction_bk8; do
    ev ${s}x --suite $s --bike_two_stage 1 --bike_overtake 1 --bike_ego_sides 1 || return 1
  done
  for s in crosswalks bigjunction; do ev ${s}_sw12 --suite $s $SWE || return 1; done
  for s in hidden_right hidden_right_sub arrows parked crosswalks crosswalks_sub bigjunction crosswalks_bk8 \
           crosswalks_sub_bk8 bigjunction_bk8 ramp_routes ramps suburban test test2 train long long2; do
    ev $s --suite $s || return 1
  done
  ev parked_600m --suite parked --route_length 600 --max_steps 4000 || return 1
  for a in long3c long3d long3e long3f; do ev $a --suite $a && ev ${a}_dense --suite $a --dense || return 1; done
  for s in ramp_routes suburban long long2; do ev ${s}_dense --suite $s --dense || return 1; done
  ev test_dense --suite test --dense --max_steps 6000 || return 1
}
steplog() {   # steplog TAG CKPT: the $STL suites again with step logs (the baseline's results were run without);
              # their results go to runs/eval/mac/steplog/, not next to the baseline's
  local TAG=$1 s o=runs/eval/mac/steplog/$1
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $2 $L --workers $W"
  for s in $STL; do
    [ -d runs/steps/mac/${TAG}_$s ] || [ -f ${o}_$s.json ] \
        || $E --suite $s --step_log runs/steps/mac/${TAG}_$s --out ${o}_$s.json || return 1
  done
}
kvmac() {   # kvmac TAG CKPT: the KeiView suite moved to this Mac (3 workers, as on the 3060 PC)
  local f=runs/eval/mac/$1_long3c_keiview.json
  [ -f $f ] || uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $2 $L --renderer keiview \
      --workers 3 --suite long3c --out $f
}
lat() {   # lat NAME CKPT: the lateral offset on Nishi-Oi, 60 routes, as the town is and without the residential
          # roads' edge lines (round 16p's), into label9/lat/
  local A="--agent model --ckpt $2 $L --osm_town osm_nishioi --routes 60 --workers $W" o=$O9/lat/$1
  [ -f $o/eval.json ] || uv run python tools/lat_offset.py run $o $A || return 1
  [ -f ${o}_noedge/eval.json ] || uv run python tools/lat_offset.py run ${o}_noedge --res_edge none $A || return 1
  uv run python tools/lat_offset.py report $o ${o}_noedge --json $o.json
}
# mc22p's results and step logs are there (label9/: 12-23): only what is missing is run
stage base_sap sap keipilot_mc22p_$H $M22 || exit 1
stage base_lat lat mc22p $M22 || exit 1
stage base_steplog steplog keipilot_mc22p_$H $M22 || exit 1
stage base_kvmac kvmac keipilot_mc22p_$H $M22 || exit 1
echo R23_BASELINE_DONE
[ -f runs/keipilot_mc24p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc24p/DONE round23_gpu || exit 1
[ -f $M24 ] && sha256_check runs/keipilot_mc24p/DONE || stage pull pull_run runs/keipilot_mc24p || exit 1
echo R23_PULL_DONE
# the gate: the held-out moments mc24p misses (mean over the moments of all the sets), against mc22p's
[ -s runs/twopc/gate_r23.json ] || { stage gate uv run python tools/give_read_report.py report --sets $HO \
    --ckpt $M22 $M24 --device mps --json runs/twopc/gate_r23.json > runs/twopc/gate_r23.txt \
    || { rm -f runs/twopc/gate_r23.json; exit 1; }; }
cat runs/twopc/gate_r23.txt
gate=$(uv run python -c "import json; print('ok' if json.load(open('runs/twopc/gate_r23.json'))['keipilot_mc24p']['all'][0] <= $GATE else 'stop')")
case "$gate" in ok|stop) ;; *) echo "no reading of runs/twopc/gate_r23.json"; exit 1;; esac
rsh "echo $gate > runs/keipilot_mc24p/GATE" || exit 1     # round23_gpu.sh waits for it before its evaluation
[ $gate = ok ] || { echo "mc24p misses more than $GATE of the held-out moments: no evaluation (go on with GATE=1)"; \
                    echo R23_GATE_STOP; exit 0; }
echo R23_GATE_OK
remote_bg round23_gpu "bash docs/multicam/rounds/round23_gpu.sh" || exit 1   # after a stop there; nothing if it runs
stage eval_sap sap keipilot_mc24p_$H $M24 || exit 1
stage lat lat mc24p $M24 || exit 1
stage eval_ks ks keipilot_mc24p_$H $M24 || exit 1
stage eval_kvmac kvmac keipilot_mc24p_$H $M24 || exit 1
echo R23_EVAL_MC24P_DONE

# ---- 6. the 3060 PC's half, the reports
stage wait_gpu remote_wait round23_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
mkdir -p runs/eval/gpu runs/steps/gpu    # the 3060 PC's results of mc22p and mc24p (KeiView, curves), for the table
rsync -a --prune-empty-dirs --exclude 'mac/' --exclude 'gpu/' --include '*/' --include '*mc22p_*.json' \
    --include '*mc24p_*.json' --exclude '*' "$(rpath runs/eval/)" runs/eval/gpu/ || exit 1
rsync -a "$(rpath runs/steps/gpu/)" runs/steps/gpu/ || exit 1   # its KeiView step logs (hidden_right, crosswalks)
rsync -a runs/eval/mac/ "$(rpath runs/eval/mac/)" || exit 1      # the Mac's results next to the 3060 PC's
uv run python tools/twopc/times_report.py runs/twopc/times.tsv runs/twopc/times_gpu.tsv --round r23 \
    | tee runs/twopc/times_r23.txt
uv run python tools/twopc/compare.py keipilot_mc22p_$H keipilot_mc24p_$H --dirs runs/eval/mac $O9/osm_sapporo \
    --dirs runs/eval/gpu runs/eval/gpu/label9/osm_sapporo --curve runs/eval/gpu/curve mc22p mc24p \
    | tee runs/twopc/compare_r23.txt
uv run python tools/lat_offset.py report $O9/lat/mc22p $O9/lat/mc24p $O9/lat/mc22p_noedge $O9/lat/mc24p_noedge \
    --json $O9/lat/mc22p_mc24p.json | tee runs/twopc/lat_r23.txt
tl() { local s; for s in $STL; do
         uv run python tools/tl_stand_report.py runs/steps/mac/keipilot_mc22p_${H}_$s runs/steps/mac/keipilot_mc24p_${H}_$s
       done
       uv run python tools/tl_stand_report.py runs/steps/gpu/keipilot_mc22p_${H}_hidden_right_keiview \
           runs/steps/gpu/keipilot_mc24p_${H}_hidden_right_keiview; }
tl | tee runs/twopc/tl_r23.txt
hold() {   # Sapporo's give-way (mc22p under label version 9: 29 / 107 made, 26 / 60 of those held for 1 s), then the zebras past a turn
  local s
  uv run python tools/hold_delay_report.py --group give $S9/keipilot_mc22p_${H}_sapporo \
      $S9/keipilot_mc24p_${H}_sapporo
  for s in bigjunction hidden_right; do
    uv run python tools/hold_delay_report.py --group cw runs/steps/mac/keipilot_mc22p_${H}_$s \
        runs/steps/mac/keipilot_mc24p_${H}_$s
  done
  for s in hidden_right crosswalks; do
    uv run python tools/hold_delay_report.py --group cw runs/steps/gpu/keipilot_mc22p_${H}_${s}_keiview \
        runs/steps/gpu/keipilot_mc24p_${H}_${s}_keiview
  done
}
hold | tee runs/twopc/hold_r23.txt
echo MC_ROUND23_DONE
