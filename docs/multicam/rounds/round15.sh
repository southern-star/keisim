#!/bin/bash
# Multi-camera KeiPilot, round 15 (mc15 -> mc16): light labels from what the cameras show, a right-arrow class, and
# priority crossings without lights in the grid towns (docs/multicam/rounds/round15_design.md, the user's go of
# 11-29). Camera resolution and the signal heads' size stay as they are (the old data stays valid).
# 0. step 0: a. how many light labels the visible-only rule changes in mc15's data (tools/tl_visible_scan.py)
#    b. mc15 on the new suites unsig / unsig_sub (KeiSim, 40 routes each) and their KeiView halves (20 each)
#    c. the diagnostic C2: mc15 on test and long3c with no signal heads drawn (--signal_heads none), the light head's
#       readings per step (tools/nosig_report.py)
# 1. data (round 14's options: --hidden_cars 1 everywhere)
#    a. unsig and unsig_sub towns (35 % of the junctions priority crossings with 止まれ), frames thinned to the
#       crossings (--focus_priority 40) and the usual give-way reasons: expert 35k + 25k, mc15's DAgger 25k + 15k
#       (takeover when it stands where the expert drives on), KeiView 10k
#    b. the right arrows again, now with the arrow key (collect.py), in place of round 14's mc_ar_* (whose frames
#       under a lit arrow cannot be told from green ones): expert 20k, mc15's DAgger 10k, KeiView 5k
# 2. mc16 = mc15 trained with --tl_visible (5 light classes; the new class starts as red) on mc15's sets and weights
#    without mc_ar_*, + the new ones (weight 2), 4 x 200k samples, --mmap
# 3. mc16 on the new suites and C2 (R15_NEW_MC16_DONE), then round 14's whole evaluation (about 30 hours)
# Every step skips what is already there. Markers in the log: R15_SCAN_DONE, R15_BASELINE_DONE, R15_COLLECT_DONE,
# R15_TRAIN_MC16_DONE, R15_NEW_MC16_DONE, then round 14's (R15_ in front) and MC_ROUND15_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--tl_visible" scripts/train.py && grep -q '"unsig_kv"' scripts/evaluate.py \
    && grep -q -- "--focus_priority" scripts/collect.py && grep -q -- "--signal_heads" scripts/evaluate.py \
    || { echo "not the code of round 15"; exit 1; }
M15=runs/keipilot_mc15/last.pt
[ -f $M15 ] || { echo "$M15 (round 14) is missing"; exit 1; }
R="--rig wide_narrow"
L="--brake_hold --red_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
mkdir -p runs/mc_work runs/steps

arg() { uv run python -c "import torch; print(' '.join(torch.load('$M15', map_location='cpu')['args']['$1']))"; }
D15=$(arg data) || exit 1
W15=$(arg dir_weight) || exit 1

# ---- 0. step 0
# a. the visible-only labels on mc15's data
[ -f runs/mc_work/tl_visible_scan.json ] || uv run python tools/tl_visible_scan.py $D15 --workers 8 \
    --out runs/mc_work/tl_visible_scan.json > runs/mc_work/tl_visible_scan.txt || exit 1
echo R15_SCAN_DONE
newsuites() {   # newsuites TAG CKPT: the unsig suites (KeiSim, KeiView) and C2
  local T=$1 E="uv run scripts/evaluate.py --agent model --ckpt $2 $L"
  local o=runs/eval/$T
  for s in unsig unsig_sub; do
    [ -f ${o}_$s.json ] || $E --suite $s --workers 6 --out ${o}_$s.json || return 1
  done
  for s in unsig_kv unsig_sub_kv; do
    [ -f ${o}_${s}_keiview.json ] || $E --suite $s --renderer keiview --workers 3 --out ${o}_${s}_keiview.json \
        || return 1
  done
  for s in test long3c; do      # C2: no signal heads drawn (the lights still work)
    [ -f ${o}_${s}_signone.json ] || $E --suite $s --signal_heads none --workers 6 --step_log runs/steps/${T}_${s}_signone \
        --out ${o}_${s}_signone.json || return 1
  done
  uv run python tools/nosig_report.py runs/steps/${T}_test_signone runs/steps/${T}_long3c_signone
}
T15=keipilot_mc15_hold_red_yh_4_1_3.5_4_0.5_0.5_10
newsuites $T15 $M15 || exit 1
echo R15_BASELINE_DONE

# ---- 1. data
UN="--town_style unsig --jam_fixes 1"
UNS="--town_style unsig_sub --jam_fixes 1"
AR="--town_style arrows --jam_fixes 1"
HC="--hidden_cars 1"
PR="--focus_yield 0.3 --focus_priority 40 --focus_reasons yield junction_blocked $HC"
# (the arrow's frames before the line are few: the arrow lights after the yellow, when most right-turners already
# wait inside the junction; 11-29: 241 of 46k expert steps on 30 routes starting before such a right turn. So the
# routes start there (--via_right), short (150-250 m, three per town), frames near arrow lanes stay and the rest is
# thinned harder: 2.6 % of the frames under a lit arrow in a 1000-frame test, 0.6 % with the usual routes)
AW="--crosswalks 0.7 --focus_yield 0.15 --focus_reasons yield junction_blocked crosswalk --npc_past_line 2 $HC"
AW="$AW --via_right 1 --focus_arrow 40 --route_min 150 --route_max 250 --episodes_per_town 3"
G="--mode dagger --ckpt $M15 --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
col() {   # col NAME ARGS...: collect.py into data/NAME, once
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py $R "$@" --out data/$n || return 1
  touch data/$n/.done
}
col mc_un_expert $UN $PR --frames 35000 --workers 10 --seed 3211 || exit 1
col mc_un_sub_expert $UNS $PR --frames 25000 --workers 10 --seed 3212 || exit 1
col mc_un_dagger_mc15 $UN $PR $G --frames 25000 --workers 6 --seed 3213 || exit 1
col mc_un_sub_dagger_mc15 $UNS $PR $G --frames 15000 --workers 6 --seed 3214 || exit 1
col mc_un_kv_expert $UN $PR --renderer keiview --episodes_per_town 3 --frames 10000 --workers 3 --seed 3215 || exit 1
col mc_ar2_expert $AR $AW --frames 20000 --workers 10 --seed 3221 || exit 1
col mc_ar2_dagger_mc15 $AR $AW $G --frames 10000 --workers 6 --seed 3222 || exit 1
col mc_ar2_kv_expert $AR $AW --renderer keiview --frames 5000 --workers 3 --seed 3223 || exit 1
echo R15_COLLECT_DONE

# ---- 2. mc16
D="" W=""
for x in $D15; do case $x in data/mc_ar_*) ;; *) D="$D $x";; esac; done
for x in $W15; do case $x in data/mc_ar_*) ;; *) W="$W $x";; esac; done
for n in mc_un_expert mc_un_sub_expert mc_un_dagger_mc15 mc_un_sub_dagger_mc15 mc_un_kv_expert mc_ar2_expert \
         mc_ar2_dagger_mc15 mc_ar2_kv_expert; do
  D="$D data/$n"; W="$W data/$n=2"
done
gb() { du -sLc "$@" | tail -1 | awk '{printf "%.1f", $1 / 1048576}'; }
echo "training data: $(gb $D) GB"
[ -f runs/keipilot_mc16/last.pt ] || {
  ls -d $D >/dev/null || exit 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible"
  uv run scripts/train.py --data $D --init $M15 --out runs/keipilot_mc16 --epochs 4 \
      --samples_per_epoch 200000 $T --dir_weight $W || exit 1; }
echo R15_TRAIN_MC16_DONE

# ---- 3. evaluation
M=runs/keipilot_mc16/last.pt
TAG=keipilot_mc16_hold_red_yh_4_1_3.5_4_0.5_0.5_10
newsuites $TAG $M || exit 1
echo R15_NEW_MC16_DONE
E="uv run scripts/evaluate.py --agent model --ckpt $M $L"
ev() { local name=$1; shift; [ -f runs/eval/${TAG}_$name.json ] || $E "$@"; }
# round 14's new suites (the bicycles with two-stage riders and overtaking, sidewalk riders, hidden right turns,
# arrows)
BKX="--bike_two_stage 1 --bike_overtake 1 --bike_ego_sides 1"
SWE="--sidewalk_bikes 12 --bike_visible 1 --bike_ego_sides 1"
for s in crosswalks_bk8 crosswalks_sub_bk8 bigjunction_bk8; do
  ev ${s}x --suite $s $BKX --workers 6 --out runs/eval/${TAG}_${s}x.json
done
for s in crosswalks bigjunction; do ev ${s}_sw12 --suite $s $SWE --workers 6 --out runs/eval/${TAG}_${s}_sw12.json; done
f=runs/eval/osm_sapporo/${TAG}_600m_sw12
[ -f $f.json ] || $E --osm_town osm_sapporo --routes 30 --route_length 600 --max_steps 4000 $SWE --workers 6 --out $f.json
for s in hidden_right hidden_right_sub arrows; do ev $s --suite $s --workers 6 --out runs/eval/${TAG}_$s.json; done
for s in hidden_right arrows; do
  ev ${s}_keiview --suite $s --renderer keiview --workers 3 --out runs/eval/${TAG}_${s}_keiview.json
done
echo R15_R14_SUITES_MC16_DONE
ev parked --suite parked --workers 6
ev parked_600m --suite parked --route_length 600 --max_steps 4000 --workers 6 --out runs/eval/${TAG}_parked_600m.json
ev parked_keiview --suite parked --renderer keiview --workers 3
echo R15_PARKED_MC16_DONE
for s in crosswalks crosswalks_sub bigjunction crosswalks_bk8 crosswalks_sub_bk8 bigjunction_bk8; do
  ev $s --suite $s --workers 6
done
ev crosswalks_keiview --suite crosswalks --renderer keiview --workers 3
ev bigjunction_keiview --suite bigjunction --renderer keiview --workers 3
echo R15_R12_SUITES_MC16_DONE
curve() {   # curve NAME CKPT: round 11's curve courses
  local n=$1 C="uv run scripts/curve_test.py --agent model --ckpt $2 $L --tp ahead"
  for ep in 0 1 2 3; do $C --weather noon --episode $ep --variants weak weak_lines --tag ${n}_weak_ep$ep || return 1; done
  $C --weather noon --variants weak weak_lines --guardrail_light flat --tag ${n}_weak_flat || return 1
  for ep in 0 1 2 3; do $C --weather noon --episode $ep --variants nolines_guard nolines_guard_nobld lines_guard \
      --tag ${n}_curve_ep$ep || return 1; done
  $C --renderer keiview --variants weak --tag ${n}_weak_keiview || return 1
}
[ -f runs/eval/curve/mc16_weak_keiview.json ] || curve mc16 $M || exit 1
echo R15_CURVE_MC16_DONE
P=3                     # --ego_patience of Sapporo's evaluations: suffix _pat3
sap() {   # Sapporo with _pat$P: sap keisim|keiview
  local batches="100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500" rend="" opt="--workers 6"
  [ $1 = keiview ] && { rend=_keiview; opt="--renderer keiview --workers 3"; batches="100 200 300"; }
  for e in $batches; do
    local f=runs/eval/osm_sapporo/${TAG}$([ $e = 100 ] || echo _ep$e)${rend}_pat$P
    [ -f $f.json ] || $E --osm_town osm_sapporo --routes 20 --episode0 $e --ego_patience $P $opt --out $f.json
  done
}
kv() {
  ev long3c_keiview --suite long3c --renderer keiview --workers 3
  ev long3c_dense_keiview --suite long3c --dense --renderer keiview --workers 3
  echo R15_TP_KV_DONE
  ev ramp_routes_keiview --suite ramp_routes --renderer keiview --workers 3
  ev suburban_keiview --suite suburban --renderer keiview --workers 3
  echo R15_NEW_KV_DONE
  sap keiview
  echo R15_SAPPORO_KV_DONE
}
ks() {
  for a in long3c long3d long3e long3f; do ev $a --suite $a --workers 6; ev ${a}_dense --suite $a --dense --workers 6; done
  echo R15_TP_KS_DONE
  ev ramp_routes --suite ramp_routes --workers 6
  ev ramps --suite ramps --workers 6
  ev suburban --suite suburban --workers 6
  ev ramp_routes_dense --suite ramp_routes --dense --workers 6
  ev suburban_dense --suite suburban --dense --workers 6
  echo R15_NEW_KS_DONE
  sap keisim
  echo R15_SAPPORO_KS_DONE
  ev test --suite test --workers 6
  ev test2 --suite test2 --workers 6
  ev train --suite train --workers 6
  ev test_dense --suite test --dense --max_steps 6000 --workers 6
  ev long --suite long --workers 6
  ev long_dense --suite long --dense --workers 6
  ev long2 --suite long2 --workers 6
  ev long2_dense --suite long2 --dense --workers 6
}
kv &
ks &
wait
echo MC_ROUND15_DONE
