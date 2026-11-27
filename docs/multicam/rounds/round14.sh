#!/bin/bash
# Multi-camera KeiPilot, round 14: the simulator elements of roadmap section 3 (PR #79) and the riders' view of the
# ego's corners (PR #80) (mc14 -> mc15). mc14 (keipilot_mc.pt, v0.12.0) has seen none of them.
# Options of every new set (the user's choice of 11-27): --bike_ego_sides 1 wherever there are riders, and
# --hidden_cars 1 (the expert waits at a two-phase right turn for a car that may be in the shadow of another,
# docs/hidden_right.md) everywhere. The five older fixes (npc_sweep, npc_axles, box_fix, bike_defer, bike_hook) stay
# off, as in every round before: on the three bicycle suites with two-stage riders and overtaking they gave the
# expert no fewer collisions and more jams (corner-fix README: none 57/60, bike_ego_sides 58, the five 56, all six 52).
# 0. mc14 on the new suites (KeiSim; arrows and hidden_right in KeiView too): the bicycle suites with two-stage riders,
#    overtaking and bike_ego_sides ("_bkx"), sidewalk riders (crosswalks, bigjunction, Sapporo 600 m x 30, "_sw12"),
#    hidden_right, hidden_right_sub, arrows
# 1. data (frames, thinned to the scenes of each element as in rounds 12 and 13; smoke tests of 11-27 on 200-300
#    frames: share of the expert's reason bicycle 21 % (expert), 18 % (mc14's DAgger))
#    a. road riders with two-stage turns and overtaking (+ 6 sidewalk riders a km as background): two-phase 15k,
#       big junction 8k, suburban 6k, mc14's DAgger 10k (two-phase), KeiView 5k
#    b. sidewalk riders in Sapporo's three training boxes (the grid towns have no unsignalised mouths, where the
#       expert gives way to them; the smoke test found none of those in 300 frames either: the set is mostly riders
#       to drive past): 10k, mc14's DAgger 6k
#    c. right turns with hidden cars (focus yield): big junction 12k, suburban 8k, mc14's DAgger 8k + 5k, KeiView 5k
#    d. right-arrow signals (town style arrows; tl_state stays green on the arrow, so the model's signal output is
#       unchanged): 12k, mc14's DAgger 8k, KeiView 5k
#    e. parked cars with mc14 driving (the old plan for mc15, roadmap 2c): two-phase 10k, road types 6k
#    ~154k frames, ~4 GB (25 KB a KeiSim frame, 42 KB a KeiView one); 55 GB free on 11-27
# 2. mc15 = mc14 trained on mc14's sets and weights (read from its checkpoint) + the new ones, 4 x 200k samples,
#    --mmap. Weights: the new sets 2 (the bicycle and sidewalk sets 1.5)
# 3. mc15 on the new suites, then round 13's whole evaluation (parked, round 12's suites, curves, towns, Sapporo,
#    KeiView): about 26 hours plus ~4 for the new suites
# Every step skips what is already there. Markers in the log: R14_BASELINE_DONE, R14_COLLECT_DONE,
# R14_TRAIN_MC15_DONE, R14_NEW_MC15_DONE, then round 13's (with R14_ in front) and MC_ROUND14_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--bike_ego_sides" scripts/collect.py && grep -q -- "--hidden_cars" scripts/collect.py \
    && grep -q '"arrows"' scripts/evaluate.py && grep -q -- "--bike_overtake" scripts/collect.py \
    || { echo "not the code with PR #79 and #80"; exit 1; }
M14=runs/keipilot_mc14/last.pt
[ -f $M14 ] || { echo "$M14 (round 13) is missing"; exit 1; }
R="--rig wide_narrow"
L="--brake_hold --red_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
BKX="--bike_two_stage 1 --bike_overtake 1 --bike_ego_sides 1"
SWE="--sidewalk_bikes 12 --bike_visible 1 --bike_ego_sides 1"

newsuites() {   # newsuites TAG CKPT [keiview]: the suites of the new elements
  local T=$1 E="uv run scripts/evaluate.py --agent model --ckpt $2 $L"
  local o=runs/eval/$T
  for s in crosswalks_bk8 crosswalks_sub_bk8 bigjunction_bk8; do
    [ -f ${o}_${s}x.json ] || $E --suite $s $BKX --workers 6 --out ${o}_${s}x.json || return 1
  done
  for s in crosswalks bigjunction; do
    [ -f ${o}_${s}_sw12.json ] || $E --suite $s $SWE --workers 6 --out ${o}_${s}_sw12.json || return 1
  done
  local f=runs/eval/osm_sapporo/${T}_600m_sw12
  [ -f $f.json ] || $E --osm_town osm_sapporo --routes 30 --route_length 600 --max_steps 4000 $SWE --workers 6 \
      --out $f.json || return 1
  for s in hidden_right hidden_right_sub arrows; do
    [ -f ${o}_$s.json ] || $E --suite $s --workers 6 --out ${o}_$s.json || return 1
  done
  [ "$3" = keiview ] || return 0
  for s in hidden_right arrows; do
    [ -f ${o}_${s}_keiview.json ] || $E --suite $s --renderer keiview --workers 3 --out ${o}_${s}_keiview.json || return 1
  done
}

# ---- 0. mc14 on the new suites
T14=keipilot_mc14_hold_red_yh_4_1_3.5_4_0.5_0.5_10
newsuites $T14 $M14 keiview || exit 1
echo R14_BASELINE_DONE

# ---- 1. data
TP="--town_style twophase --jam_fixes 1"
RT="--town_style roadtypes --jam_fixes 1"
SUB="--town_style suburban --jam_fixes 1"
BJ="--town_style bigjunction --jam_fixes 1"
AR="--town_style arrows --jam_fixes 1"
OSM="--osm_towns osm_sapporo_n osm_sapporo_e osm_sapporo_s --jam_fixes 1 --ego_cross_rate 0.3"
HC="--hidden_cars 1"
CW="--crosswalks 0.7 --crosswalk_spawn 3 --focus_yield 0.15 --focus_crosswalk 30"
# a. road riders (round 12's CK + two-stage, overtaking, the ego's corners, background sidewalk riders)
CK="$CW --focus_reasons yield junction_blocked crosswalk bicycle --bicycles 8 --bike_visible 1 --focus_bicycle 15"
CK="$CK --npc_past_line 2 --bike_sweep 1 $BKX --sidewalk_bikes 6 $HC"
# b. sidewalk riders in Sapporo
SW="--focus_yield 0.15 --focus_reasons yield junction_blocked bicycle $SWE --focus_bicycle 15 $HC"
# c. right turns with hidden cars
HR="--crosswalks 0.7 --focus_yield 0.15 --focus_reasons yield junction_blocked --npc_past_line 2 $HC"
# d. right arrows (thinned less: the arrow's frames are the expert's reason curve or cruise)
AW="--crosswalks 0.7 --focus_yield 0.3 --focus_reasons yield junction_blocked crosswalk --npc_past_line 2 $HC"
# e. parked cars (round 13's C)
PK="--parked 4 --dart_out 0.6 --focus_yield 0.15 --focus_parked 30 --focus_reasons yield junction_blocked parked $HC"
G="--mode dagger --ckpt $M14 --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
col() {   # col NAME ARGS...: collect.py into data/NAME, once
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py $R "$@" --out data/$n || return 1
  touch data/$n/.done
}
col mc_bkx_expert $TP $CK --frames 15000 --workers 10 --seed 3161 || exit 1
col mc_bkx_bj_expert $BJ $CK --frames 8000 --workers 10 --seed 3162 || exit 1
col mc_bkx_sub_expert $SUB $CK --frames 6000 --workers 10 --seed 3163 || exit 1
col mc_bkx_dagger_mc14 $TP $CK $G --frames 10000 --workers 6 --seed 3164 || exit 1
col mc_bkx_kv_expert $TP $CK --renderer keiview --episodes_per_town 3 --frames 5000 --workers 3 --seed 3165 || exit 1
col mc_sw_osm_expert $OSM $SW --frames 10000 --workers 10 --seed 3171 || exit 1
col mc_sw_osm_dagger_mc14 $OSM $SW $G --frames 6000 --workers 6 --seed 3172 || exit 1
col mc_hr_expert $BJ $HR --frames 12000 --workers 10 --seed 3181 || exit 1
col mc_hr_sub_expert $SUB $HR --frames 8000 --workers 10 --seed 3182 || exit 1
col mc_hr_dagger_mc14 $BJ $HR $G --frames 8000 --workers 6 --seed 3183 || exit 1
col mc_hr_sub_dagger_mc14 $SUB $HR $G --frames 5000 --workers 6 --seed 3184 || exit 1
col mc_hr_kv_expert $BJ $HR --renderer keiview --episodes_per_town 3 --frames 5000 --workers 3 --seed 3185 || exit 1
col mc_ar_expert $AR $AW --frames 12000 --workers 10 --seed 3191 || exit 1
col mc_ar_dagger_mc14 $AR $AW $G --frames 8000 --workers 6 --seed 3192 || exit 1
col mc_ar_kv_expert $AR $AW --renderer keiview --episodes_per_town 3 --frames 5000 --workers 3 --seed 3193 || exit 1
col mc_pk_dagger_mc14 $TP $PK $G --frames 10000 --workers 6 --seed 3201 || exit 1
col mc_pk_rt_dagger_mc14 $RT $PK $G --frames 6000 --workers 6 --seed 3202 || exit 1
echo R14_COLLECT_DONE

# ---- 2. mc15
arg() { uv run python -c "import torch; print(' '.join(torch.load('$M14', map_location='cpu')['args']['$1']))"; }
D=$(arg data) || exit 1
W=$(arg dir_weight) || exit 1
for n in mc_bkx_expert mc_bkx_bj_expert mc_bkx_sub_expert mc_bkx_dagger_mc14 mc_bkx_kv_expert mc_sw_osm_expert \
         mc_sw_osm_dagger_mc14; do
  D="$D data/$n"; W="$W data/$n=1.5"
done
for n in mc_hr_expert mc_hr_sub_expert mc_hr_dagger_mc14 mc_hr_sub_dagger_mc14 mc_hr_kv_expert mc_ar_expert \
         mc_ar_dagger_mc14 mc_ar_kv_expert mc_pk_dagger_mc14 mc_pk_rt_dagger_mc14; do
  D="$D data/$n"; W="$W data/$n=2"
done
gb() { du -sLc "$@" | tail -1 | awk '{printf "%.1f", $1 / 1048576}'; }
echo "training data: $(gb $D) GB"
[ -f runs/keipilot_mc15/last.pt ] || {
  ls -d $D >/dev/null || exit 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap"
  uv run scripts/train.py --data $D --init $M14 --out runs/keipilot_mc15 --epochs 4 \
      --samples_per_epoch 200000 $T --dir_weight $W || exit 1; }
echo R14_TRAIN_MC15_DONE

# ---- 3. evaluation
M=runs/keipilot_mc15/last.pt
TAG=keipilot_mc15_hold_red_yh_4_1_3.5_4_0.5_0.5_10
newsuites $TAG $M keiview || exit 1
echo R14_NEW_MC15_DONE
E="uv run scripts/evaluate.py --agent model --ckpt $M $L"
ev() { local name=$1; shift; [ -f runs/eval/${TAG}_$name.json ] || $E "$@"; }
ev parked --suite parked --workers 6
ev parked_600m --suite parked --route_length 600 --max_steps 4000 --workers 6 --out runs/eval/${TAG}_parked_600m.json
ev parked_keiview --suite parked --renderer keiview --workers 3
echo R14_PARKED_MC15_DONE
for s in crosswalks crosswalks_sub bigjunction crosswalks_bk8 crosswalks_sub_bk8 bigjunction_bk8; do
  ev $s --suite $s --workers 6
done
ev crosswalks_keiview --suite crosswalks --renderer keiview --workers 3
ev bigjunction_keiview --suite bigjunction --renderer keiview --workers 3
echo R14_R12_SUITES_MC15_DONE
curve() {   # curve NAME CKPT: round 11's curve courses
  local n=$1 C="uv run scripts/curve_test.py --agent model --ckpt $2 $L --tp ahead"
  for ep in 0 1 2 3; do $C --weather noon --episode $ep --variants weak weak_lines --tag ${n}_weak_ep$ep || return 1; done
  $C --weather noon --variants weak weak_lines --guardrail_light flat --tag ${n}_weak_flat || return 1
  for ep in 0 1 2 3; do $C --weather noon --episode $ep --variants nolines_guard nolines_guard_nobld lines_guard \
      --tag ${n}_curve_ep$ep || return 1; done
  $C --renderer keiview --variants weak --tag ${n}_weak_keiview || return 1
}
[ -f runs/eval/curve/mc15_weak_keiview.json ] || curve mc15 $M || exit 1
echo R14_CURVE_MC15_DONE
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
  echo R14_TP_KV_DONE
  ev ramp_routes_keiview --suite ramp_routes --renderer keiview --workers 3
  ev suburban_keiview --suite suburban --renderer keiview --workers 3
  echo R14_NEW_KV_DONE
  sap keiview
  echo R14_SAPPORO_KV_DONE
}
ks() {
  for a in long3c long3d long3e long3f; do ev $a --suite $a --workers 6; ev ${a}_dense --suite $a --dense --workers 6; done
  echo R14_TP_KS_DONE
  ev ramp_routes --suite ramp_routes --workers 6
  ev ramps --suite ramps --workers 6
  ev suburban --suite suburban --workers 6
  ev ramp_routes_dense --suite ramp_routes --dense --workers 6
  ev suburban_dense --suite suburban --dense --workers 6
  echo R14_NEW_KS_DONE
  sap keisim
  echo R14_SAPPORO_KS_DONE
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
echo MC_ROUND14_DONE
