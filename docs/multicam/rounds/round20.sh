#!/bin/bash
# Two-machine round 20 (mc20p -> mc21p), the Mac mini's half. Topic: the two weak spots that keep mc20p from a
# pre-release (docs/roadmap.md 2l, against v0.13.0 = mc16):
#   - Sapporo's stop / give-way crossings (KeiSim): collisions 3 -> 7 of 330. Five are at the give-way point after a
#     止まれ: mc20p drives on where the expert's target drops 2.8 -> 1.2 -> 0 m/s (811, 1014, 1010), or stops and
#     keeps its target at 0.25-0.65 m/s for about a second after the expert's has gone up to 5.5 m/s and is hit while
#     crossing (1110, 219). mc16 and mc19p finish all five. YieldHold did not act. Round 19's sets had no priority
#     crossings; its --stopped_keep 0.6 may have changed how the car stops and sets off (not checked).
#   - the zebra past a turn after a red wait (KeiView): right-turn crosswalk violations 0 -> 2 -> 9 of about 300
#     (mc18p, mc19p, mc20p). The light is read right; the expert drops its target to 0 within 1.5-2 s of the people,
#     mc20p keeps 5-7 m/s or slows and goes up again. Crosswalk violations in all: 29 (mc16) -> 43.
# The recipe: mc20p's DAgger (and the expert in Sapporo's training boxes) at priority crossings, frames from 40 m
# before them in focus (--focus_priority 40, round 15's recipe for mc16) with the give-way reasons; at signalised
# right turns with people at the zebras past them (round 18's --crosswalk_spawn 1.5 --focus_crosswalk 8) and the
# red-light frames in focus. --stopped_keep back to its default (0.25) in every set. --freeze_takeover 4 stays (it
# hands over where the model stands and the expert drives on, the late start of 1110 and 219).
# New measure: tools/hold_delay_report.py reads step logs: how late the model's target follows the expert's to a
# hold (give-way reasons in Sapporo; crosswalk reasons in KeiSim's bigjunction and hidden_right and KeiView's
# hidden_right and crosswalks), how often it asks for more than 3 m/s while the expert holds, and how late it sets
# off after the expert does (runs/twopc/hold_r20.txt).
# The Mac collects the KeiSim sets and runs the KeiSim evaluation on MPS (bench/run_script.py, KEI_DEVICE=mps) and
# the KeiView suite long3c. The RTX 3060 PC (ssh kei3060) collects the KeiView sets, trains, runs the other KeiView
# suites and the curve courses (round20_gpu.sh, started from here).
# mc20p's results of round 19 are the baseline (same evaluation code; runs/eval/mac/keipilot_mc20p_*, the step logs
# runs/steps/mac/keipilot_mc20p_*, the lateral offsets runs/eval/mac/lat/mc20p*, the 3060 PC's KeiView ones), so
# the only baseline run here is Sapporo again with step logs (round 19 ran it without). Same machine only: KeiSim
# and long3c KeiView on the Mac, the rest on the 3060 PC.
# 0. checks: same commit on both machines, node here (KeiView), mc20p's weights here (its DONE), start
#    round20_gpu.sh there
# 1. data (Mac, KeiSim): Sapporo's training boxes (osm_sapporo_n/e/s), priority crossings: the expert 6k, mc20p's
#    DAgger 12k; unsig towns, mc20p's DAgger 8k; signalised right turns in big-junction towns with people at the
#    zebras past them, mc20p's DAgger 8k
# 2. push the sets (data/NAME/.done last); the 3060 PC trains mc21p = mc20p + the new sets (weight 2), 4 x 200k
# 3. while it collects and trains: mc20p in Sapporo (300 routes) with step logs
# 4. pull mc21p (DONE: sha256 of last.pt); round 19's KeiSim suites (Sapporo and the $STL suites with step logs), the
#    lateral offset on Nishi-Oi, long3c in KeiView
# 5. wait for the 3060 PC's half, report the times (runs/twopc/times_r20.txt), mc20p and mc21p side by side
#    (runs/twopc/compare_r20.txt: tools/twopc/compare.py), the offsets (runs/twopc/lat_r20.txt), the light readings
#    at the line (runs/twopc/tl_r20.txt) and the hold and start delays (runs/twopc/hold_r20.txt)
# Every step skips what is already there, so the script can be run again after a stop. Markers in the log:
# R20_CHECKS_DONE, R20_COLLECT_DONE, R20_PUSH_DONE, R20_BASELINE_DONE, R20_PULL_DONE, R20_EVAL_MC21P_DONE,
# MC_ROUND20_DONE.
#   WORKERS     evaluate.py's workers on this Mac for KeiSim (default 10, bench/BENCHMARK.md); KeiView: 3
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--start_hold" scripts/evaluate.py && grep -q -- "--via_right" scripts/collect.py \
    && grep -q -- "--stopped_keep" scripts/collect.py && grep -q -- "--step_log" scripts/evaluate.py \
    && [ -f bench/run_script.py ] && [ -f tools/lat_offset.py ] && [ -f tools/twopc/compare.py ] \
    && grep -q -- "--focus_priority" scripts/collect.py && grep -q -- "--focus_crosswalk" scripts/collect.py \
    && [ -f tools/tl_stand_report.py ] && [ -f tools/hold_delay_report.py ] || { echo "not the code of round 20"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView suite would stop (brew install node; npm ci in web/)"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r20 KEI_DEVICE=mps
W=${WORKERS:-10}
M20=runs/keipilot_mc20p/last.pt         # round 19's result, pulled then (the init of mc21p, the DAgger's driver)
M21=runs/keipilot_mc21p/last.pt
R="--rig wide_narrow"
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
STL="hidden_right long3c bigjunction test2"     # the KeiSim suites with step logs (runs/steps/mac/TAG_SUITE)
mkdir -p runs/twopc runs/eval/mac/osm_sapporo runs/eval/mac/lat runs/eval/mac/steplog/osm_sapporo runs/steps/mac

# ---- 0. checks
same_code || exit 1
[ -f $M20 ] && sha256_check runs/keipilot_mc20p/DONE || { echo "no mc20p here (round 19 pulls it)"; exit 1; }
r20=$(rsh "sha256sum $M20" | cut -d' ' -f1)
[ "$(sha256 $M20 | cut -d' ' -f1)" = "$r20" ] || { echo "$M20 differs from the 3060 PC's"; exit 1; }
remote_bg round20_gpu "bash docs/multicam/rounds/round20_gpu.sh" || exit 1
echo R20_CHECKS_DONE

# ---- 1. data (the set names are also round20_gpu.sh's SETS)
OSM="--osm_towns osm_sapporo_n osm_sapporo_e osm_sapporo_s --jam_fixes 1 --ego_patience 3 --episodes_per_town 2"
UN="--town_style unsig --jam_fixes 1"
BJ="--town_style bigjunction --jam_fixes 1 --via_right 0.8"   # hidden_right's towns, signalised right turns
# priority crossings (round 15's): frames from 40 m before a crossing without lights to its end, the give-way reasons
PR="--hidden_cars 1 --focus_yield 0.3 --focus_priority 40 --focus_reasons yield crossing stop_sign junction_blocked"
# the zebra past a right turn after a red wait (round 18's people at the zebras, round 19's red-light focus)
CW="--hidden_cars 1 --crosswalks 0.7 --crosswalk_spawn 1.5 --focus_crosswalk 8 --focus_yield 0.15"
CW="$CW --focus_reasons red_light crosswalk pedestrian yield junction_blocked --npc_past_line 2"
G="--mode dagger --ckpt $M20 --device mps --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
SETS="mc_r20_gw_osm_expert mc_r20_gw_osm_dagger_mc20p mc_r20_gw_un_dagger_mc20p mc_r20_cw_dagger_mc20p"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py $R "$@" --out data/$n || return 1
  git rev-parse HEAD > data/$n/.done
}
collect() {
  col mc_r20_gw_osm_expert $OSM $PR --frames 6000 --workers 10 --seed 4501 || return 1
  col mc_r20_gw_osm_dagger_mc20p $OSM $PR $G --frames 12000 --workers 6 --seed 4502 || return 1
  col mc_r20_gw_un_dagger_mc20p $UN $PR $G --frames 8000 --workers 6 --seed 4503 || return 1
  col mc_r20_cw_dagger_mc20p $BJ $CW $G --frames 8000 --workers 6 --seed 4504
}
[ -f data/mc_r20_cw_dagger_mc20p/.done ] || stage collect collect || exit 1
echo R20_COLLECT_DONE

# ---- 2. to the 3060 PC (it trains when these and its KeiView sets are there)
push() { local n; for n in $SETS; do push_set data/$n || return 1; done; }
stage push push || exit 1
echo R20_PUSH_DONE

# ---- 3.-4. evaluation on this Mac
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
ks() {   # ks TAG CKPT: round 16p's KeiSim suites, into runs/eval/mac/ (the $STL suites with step logs)
  local TAG=$1 C=$2 o=runs/eval/mac/$1 a e f s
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
    [ -f $f.json ] || $E --osm_town osm_sapporo --routes 20 --episode0 $e --ego_patience 3 \
        --step_log runs/steps/mac/${TAG}_sapporo --out $f.json || return 1
  done
}
sap_steplog() {   # sap_steplog TAG CKPT: ks's Sapporo batches again with step logs (round 19 ran them without);
                  # their results go to runs/eval/mac/steplog/osm_sapporo/, not next to the baseline's
  local TAG=$1 e f
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $2 $L --workers $W"
  for e in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500; do
    f=runs/eval/mac/steplog/osm_sapporo/${TAG}$([ $e = 100 ] || echo _ep$e)_pat3
    [ -f $f.json ] || $E --osm_town osm_sapporo --routes 20 --episode0 $e --ego_patience 3 \
        --step_log runs/steps/mac/${TAG}_sapporo --out $f.json || return 1
  done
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
          # roads' edge lines (round 16p's), into runs/eval/mac/lat/
  local A="--agent model --ckpt $2 $L --osm_town osm_nishioi --routes 60 --workers $W" o=runs/eval/mac/lat/$1
  [ -f $o/eval.json ] || uv run python tools/lat_offset.py run $o $A || return 1
  [ -f ${o}_noedge/eval.json ] || uv run python tools/lat_offset.py run ${o}_noedge --res_edge none $A || return 1
  uv run python tools/lat_offset.py report $o ${o}_noedge --json $o.json
}
# mc20p's step logs in Sapporo, while the 3060 PC trains (its other results and step logs are round 19's)
stage base_sap_steplog sap_steplog keipilot_mc20p_$H $M20 || exit 1
stage base_steplog steplog keipilot_mc20p_$H $M20 || exit 1   # round 19 ran these with step logs; only if missing
stage base_kvmac kvmac keipilot_mc20p_$H $M20 || exit 1       # likewise
echo R20_BASELINE_DONE
[ -f runs/keipilot_mc21p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc21p/DONE round20_gpu || exit 1
[ -f $M21 ] && sha256_check runs/keipilot_mc21p/DONE || stage pull pull_run runs/keipilot_mc21p || exit 1
echo R20_PULL_DONE
stage eval_ks ks keipilot_mc21p_$H $M21 || exit 1
stage lat lat mc21p $M21 || exit 1
stage eval_kvmac kvmac keipilot_mc21p_$H $M21 || exit 1
echo R20_EVAL_MC21P_DONE

# ---- 5. the 3060 PC's half, the reports
stage wait_gpu remote_wait round20_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
mkdir -p runs/eval/gpu runs/steps/gpu    # the 3060 PC's results of mc20p and mc21p (KeiView, curves), for the table
rsync -a --prune-empty-dirs --exclude 'mac/' --exclude 'gpu/' --include '*/' --include '*mc20p_*.json' \
    --include '*mc21p_*.json' --exclude '*' "$(rpath runs/eval/)" runs/eval/gpu/ || exit 1
rsync -a "$(rpath runs/steps/gpu/)" runs/steps/gpu/ || exit 1   # its KeiView step logs (hidden_right, crosswalks)
rsync -a runs/eval/mac/ "$(rpath runs/eval/mac/)" || exit 1      # the Mac's results next to the 3060 PC's
uv run python tools/twopc/times_report.py runs/twopc/times.tsv runs/twopc/times_gpu.tsv --round r20 \
    | tee runs/twopc/times_r20.txt
uv run python tools/twopc/compare.py keipilot_mc20p_$H keipilot_mc21p_$H --dirs runs/eval/mac runs/eval/mac/osm_sapporo \
    --dirs runs/eval/gpu runs/eval/gpu/osm_sapporo --curve runs/eval/gpu/curve mc20p mc21p | tee runs/twopc/compare_r20.txt
uv run python tools/lat_offset.py report runs/eval/mac/lat/mc20p runs/eval/mac/lat/mc21p runs/eval/mac/lat/mc20p_noedge \
    runs/eval/mac/lat/mc21p_noedge --json runs/eval/mac/lat/mc20p_mc21p.json | tee runs/twopc/lat_r20.txt
tl() { local s; for s in $STL; do
         uv run python tools/tl_stand_report.py runs/steps/mac/keipilot_mc20p_${H}_$s runs/steps/mac/keipilot_mc21p_${H}_$s
       done
       uv run python tools/tl_stand_report.py runs/steps/gpu/keipilot_mc20p_${H}_hidden_right_keiview \
           runs/steps/gpu/keipilot_mc21p_${H}_hidden_right_keiview; }
tl | tee runs/twopc/tl_r20.txt
hold() {   # Sapporo's give-way, then the zebras past a turn (KeiSim, KeiView)
  local s
  uv run python tools/hold_delay_report.py --group give runs/steps/mac/keipilot_mc20p_${H}_sapporo \
      runs/steps/mac/keipilot_mc21p_${H}_sapporo
  for s in bigjunction hidden_right; do
    uv run python tools/hold_delay_report.py --group cw runs/steps/mac/keipilot_mc20p_${H}_$s \
        runs/steps/mac/keipilot_mc21p_${H}_$s
  done
  for s in hidden_right crosswalks; do
    uv run python tools/hold_delay_report.py --group cw runs/steps/gpu/keipilot_mc20p_${H}_${s}_keiview \
        runs/steps/gpu/keipilot_mc21p_${H}_${s}_keiview
  done
}
hold | tee runs/twopc/hold_r20.txt
echo MC_ROUND20_DONE
