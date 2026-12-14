#!/bin/bash
# Two-machine round 19 (mc19p -> mc20p), the Mac mini's half. Topic: the light while the car waits for a right turn,
# the weak spot that round 18's evaluation left (docs/roadmap.md 2k):
#   - red-light routes 5 -> 8 (mc18p -> mc19p). Of the 5 new ones, run again with step logs, mc19p repeats 4 and
#     mc18p none. At signalised right turns the car stands 3-7 m before the stop line and reads the red as "none"
#     (hidden_right #10, KeiSim and KeiView) or "green" (long3c #1), its own target goes up to 3.7-5.3 m/s and it
#     crosses the line on red; mc18p read red at the same places. The safety layer's RedHold acts on the model's own
#     red / yellow only, so it cannot hold these (and carrying an earlier red over would not either: hidden_right #10
#     never read red there). long3c #8 is the expert's (its target stays 10 m/s on red): not this round's.
# The recipe: mc19p's DAgger and the expert at signalised right turns (--via_right 0.8 in big-junction and suburban
# towns; two-phase towns' random routes for long3c's kind), the red-light frames in focus (--focus_reasons red_light)
# and more of the standing frames kept (--stopped_keep 0.6, default 0.25: the frames of the wait at a red near the
# line, whose visible-only light label is red when a camera shows the lamp). --freeze_takeover 4 stays as in round 18
# (it hands over only where the expert drives on, so it adds no "go" at a red).
# New measure: tools/tl_stand_report.py reads the step logs of hidden_right, long3c, bigjunction and test2 (KeiSim)
# for mc19p (run here while the 3060 PC trains) and mc20p: what the model reads while it stands at a red or yellow
# near the stop line, and the steps where it does not read red at a red and asks to go (runs/twopc/tl_r19.txt).
# The Mac collects the KeiSim sets and runs the KeiSim evaluation on MPS (bench/run_script.py, KEI_DEVICE=mps) and
# the KeiView suite long3c. The RTX 3060 PC (ssh kei3060) collects the KeiView sets, trains, runs the other KeiView
# suites and the curve courses (round19_gpu.sh, started from here).
# mc19p's results of round 18 are the baseline (same evaluation code; the Mac's KeiSim results
# runs/eval/mac/keipilot_mc19p_*, the lateral offsets runs/eval/mac/lat/mc19p*, the 3060 PC's KeiView ones
# runs/eval/keipilot_mc19p_*_keiview), so there is no baseline run but the step logs. Same machine only: KeiSim and
# long3c KeiView on the Mac, the rest on the 3060 PC.
# 0. checks: same commit on both machines, node here (KeiView), mc19p's weights here (its DONE), start
#    round19_gpu.sh there
# 1. data (Mac, KeiSim): signalised right turns in big-junction towns: the expert 6k, mc19p's DAgger 12k; the same
#    DAgger in suburban towns 8k; two-phase towns (random routes) mc19p's DAgger 10k
# 2. push the sets (data/NAME/.done last); the 3060 PC trains mc20p = mc19p + the new sets (weight 2), 4 x 200k
# 3. while it collects and trains: mc19p's step logs (hidden_right, long3c, bigjunction, test2; KeiSim)
# 4. pull mc20p (DONE: sha256 of last.pt); round 18's KeiSim suites (the four above with step logs), the lateral
#    offset on Nishi-Oi, long3c in KeiView
# 5. wait for the 3060 PC's half, report the times (runs/twopc/times_r19.txt), mc19p and mc20p side by side
#    (runs/twopc/compare_r19.txt: tools/twopc/compare.py), the offsets (runs/twopc/lat_r19.txt) and the light
#    readings at the line (runs/twopc/tl_r19.txt)
# Every step skips what is already there, so the script can be run again after a stop. Markers in the log:
# R19_CHECKS_DONE, R19_COLLECT_DONE, R19_PUSH_DONE, R19_BASELINE_DONE, R19_PULL_DONE, R19_EVAL_MC20P_DONE,
# MC_ROUND19_DONE.
#   WORKERS     evaluate.py's workers on this Mac for KeiSim (default 10, bench/BENCHMARK.md); KeiView: 3
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--start_hold" scripts/evaluate.py && grep -q -- "--via_right" scripts/collect.py \
    && grep -q -- "--stopped_keep" scripts/collect.py && grep -q -- "--step_log" scripts/evaluate.py \
    && [ -f bench/run_script.py ] && [ -f tools/lat_offset.py ] && [ -f tools/twopc/compare.py ] \
    && [ -f tools/tl_stand_report.py ] || { echo "not the code of round 19"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView suite would stop (brew install node; npm ci in web/)"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r19 KEI_DEVICE=mps
W=${WORKERS:-10}
M19=runs/keipilot_mc19p/last.pt         # round 18's result, pulled then (the init of mc20p, the DAgger's driver)
M20=runs/keipilot_mc20p/last.pt
R="--rig wide_narrow"
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
STL="hidden_right long3c bigjunction test2"     # the KeiSim suites with step logs (runs/steps/mac/TAG_SUITE)
mkdir -p runs/twopc runs/eval/mac/osm_sapporo runs/eval/mac/lat runs/eval/mac/steplog runs/steps/mac

# ---- 0. checks
same_code || exit 1
[ -f $M19 ] && sha256_check runs/keipilot_mc19p/DONE || { echo "no mc19p here (round 18 pulls it)"; exit 1; }
r19=$(rsh "sha256sum $M19" | cut -d' ' -f1)
[ "$(sha256 $M19 | cut -d' ' -f1)" = "$r19" ] || { echo "$M19 differs from the 3060 PC's"; exit 1; }
remote_bg round19_gpu "bash docs/multicam/rounds/round19_gpu.sh" || exit 1
echo R19_CHECKS_DONE

# ---- 1. data (the set names are also round19_gpu.sh's SETS)
TP="--town_style twophase --jam_fixes 1"
BJ="--town_style bigjunction --jam_fixes 1"      # hidden_right's towns: two-lane main roads (via_right needs them)
SU="--town_style suburban --jam_fixes 1"         # hidden_right_sub's
RR="--hidden_cars 1 --crosswalks 0.7 --focus_yield 0.15 --focus_reasons red_light yield junction_blocked"
RR="$RR --npc_past_line 2 --stopped_keep 0.6"
G="--mode dagger --ckpt $M19 --device mps --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
SETS="mc_r19_rr_expert mc_r19_rr_dagger_mc19p mc_r19_rr_su_dagger_mc19p mc_r19_rr_tp_dagger_mc19p"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py $R "$@" --out data/$n || return 1
  git rev-parse HEAD > data/$n/.done
}
collect() {
  col mc_r19_rr_expert $BJ $RR --via_right 0.8 --frames 6000 --workers 10 --seed 4401 || return 1
  col mc_r19_rr_dagger_mc19p $BJ $RR --via_right 0.8 $G --frames 12000 --workers 6 --seed 4402 || return 1
  col mc_r19_rr_su_dagger_mc19p $SU $RR --via_right 0.8 $G --frames 8000 --workers 6 --seed 4403 || return 1
  col mc_r19_rr_tp_dagger_mc19p $TP $RR $G --frames 10000 --workers 6 --seed 4404
}
[ -f data/mc_r19_rr_tp_dagger_mc19p/.done ] || stage collect collect || exit 1
echo R19_COLLECT_DONE

# ---- 2. to the 3060 PC (it trains when these and its KeiView sets are there)
push() { local n; for n in $SETS; do push_set data/$n || return 1; done; }
stage push push || exit 1
echo R19_PUSH_DONE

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
    [ -f $f.json ] || $E --osm_town osm_sapporo --routes 20 --episode0 $e --ego_patience 3 --out $f.json || return 1
  done
}
steplog() {   # steplog TAG CKPT: the $STL suites again with step logs (the baseline's results were run without);
              # their results go to runs/eval/mac/steplog/, not next to the baseline's
  local TAG=$1 s o=runs/eval/mac/steplog/$1
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $2 $L --workers $W"
  for s in $STL; do
    [ -f ${o}_$s.json ] || $E --suite $s --step_log runs/steps/mac/${TAG}_$s --out ${o}_$s.json || return 1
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
# mc19p's step logs, while the 3060 PC trains (its other results are round 18's)
stage base_steplog steplog keipilot_mc19p_$H $M19 || exit 1
stage base_kvmac kvmac keipilot_mc19p_$H $M19 || exit 1     # round 18 ran it; only if it is missing
echo R19_BASELINE_DONE
[ -f runs/keipilot_mc20p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc20p/DONE round19_gpu || exit 1
[ -f $M20 ] && sha256_check runs/keipilot_mc20p/DONE || stage pull pull_run runs/keipilot_mc20p || exit 1
echo R19_PULL_DONE
stage eval_ks ks keipilot_mc20p_$H $M20 || exit 1
stage lat lat mc20p $M20 || exit 1
stage eval_kvmac kvmac keipilot_mc20p_$H $M20 || exit 1
echo R19_EVAL_MC20P_DONE

# ---- 5. the 3060 PC's half, the reports
stage wait_gpu remote_wait round19_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
mkdir -p runs/eval/gpu runs/steps/gpu    # the 3060 PC's results of mc19p and mc20p (KeiView, curves), for the table
rsync -a --prune-empty-dirs --exclude 'mac/' --exclude 'gpu/' --include '*/' --include '*mc19p_*.json' \
    --include '*mc20p_*.json' --exclude '*' "$(rpath runs/eval/)" runs/eval/gpu/ || exit 1
rsync -a "$(rpath runs/steps/gpu/)" runs/steps/gpu/ || exit 1   # its hidden_right KeiView step logs
rsync -a runs/eval/mac/ "$(rpath runs/eval/mac/)" || exit 1      # the Mac's results next to the 3060 PC's
uv run python tools/twopc/times_report.py runs/twopc/times.tsv runs/twopc/times_gpu.tsv --round r19 \
    | tee runs/twopc/times_r19.txt
uv run python tools/twopc/compare.py keipilot_mc19p_$H keipilot_mc20p_$H --dirs runs/eval/mac runs/eval/mac/osm_sapporo \
    --dirs runs/eval/gpu runs/eval/gpu/osm_sapporo --curve runs/eval/gpu/curve mc19p mc20p | tee runs/twopc/compare_r19.txt
uv run python tools/lat_offset.py report runs/eval/mac/lat/mc19p runs/eval/mac/lat/mc20p runs/eval/mac/lat/mc19p_noedge \
    runs/eval/mac/lat/mc20p_noedge --json runs/eval/mac/lat/mc19p_mc20p.json | tee runs/twopc/lat_r19.txt
tl() { local s; for s in $STL; do
         uv run python tools/tl_stand_report.py runs/steps/mac/keipilot_mc19p_${H}_$s runs/steps/mac/keipilot_mc20p_${H}_$s
       done
       uv run python tools/tl_stand_report.py runs/steps/gpu/keipilot_mc19p_${H}_hidden_right_keiview \
           runs/steps/gpu/keipilot_mc20p_${H}_hidden_right_keiview; }
tl | tee runs/twopc/tl_r19.txt
echo MC_ROUND19_DONE
