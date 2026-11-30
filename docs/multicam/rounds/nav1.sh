#!/bin/bash
# Navigation P3, round 1 (docs/navigation.md, chapter 6): the route ahead as an input, and stopping at the destination
# (mc14 -> nav1 -> nav2). Needs the code of navigation P3 (KeiEnv.route_input, collect.py --route_input / --nav_prob,
# train.py --route_input, evaluate.py --stop_at_goal) on top of P2 (scripts/navmap_suite.py).
# 0. mc14 (keipilot_mc.pt, v0.12.0) on the map-error suite (P2's measurement, not run before: no PyTorch where P2 was
#    written), on the nav suite's 20 routes and Nishioi's, and with --stop_at_goal: mc14 has no idea where the
#    destination is, so it should drive on past it (overshoot) on every route.
# 1. data, every frame with the route input (--route_input 1). 70 % of the episodes go to a random destination on the
#    town's lanes and stop there (--nav_prob 0.7; the expert's reason "goal"), 30 % are random routes as before (the
#    route input with no destination: goal_d inf), so the model learns both. 30 % of the destination episodes are
#    guided by the town's road map with small errors (--map_guide 0.3 --map_error shift=3,drop=0.05): command, target
#    point and route input from the map, the expert on the town's lanes (P2's guide="map"). Two-phase (the nav
#    suite's style, other towns), suburban, Sapporo's training boxes, KeiView. Routes 300-600 m as always: a stop at
#    the end of every 300-600 m (estimate: a few % of the frames slowing for it; 11 % on 80-120 m routes).
# 2. nav1 = mc14 + the route input (train.py --route_input; its encoder starts at zero, so nav1 starts as mc14),
#    trained on mc14's sets (route unknown) + the new ones, 3 x 200k samples, the new sets x2.
# 3. nav1's DAgger on the same towns (it gets the route input; --freeze_takeover as round 13) -> nav2.
# 4. nav1 and nav2: the map-error suite with --stop_at_goal (nav suite and Nishioi), the plain nav suite (no stop:
#    the route input with goal_d inf), and the town suites and Sapporo to see nothing else got worse.
# 5. nav1 and nav2 to ONNX for the browser pilot (web/models/keipilot_nav1.onnx, keipilot_nav2.onnx).
# Written without a GPU and not run end to end: the KeiSim collect.py commands of step 1 were tried on 300 frames each
# (none of those reached a destination: 300 frames are about one 300-600 m trip), step 3's DAgger on 200 frames with a
# random two-camera route-input model on the CPU, train.py --route_input on 4 CPU iterations (one camera, tiny data).
# The KeiView set was not tried (no Node.js there). Every step skips what is already there.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--route_input" scripts/collect.py && grep -q -- "--stop_at_goal" scripts/evaluate.py \
    && grep -q -- "--route_input" scripts/train.py \
    || { echo "not the code of navigation P3"; exit 1; }
MMAP=${MMAP:-1}
M14=runs/keipilot_mc14/last.pt
[ -f $M14 ] || { echo "$M14 (round 13) is missing"; exit 1; }
R="--rig wide_narrow"
L="--brake_hold --red_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
NS="uv run scripts/navmap_suite.py --agent model $L --workers 6"

# ---- 0. mc14
$NS --ckpt $M14 --tag mc14 || exit 1
$NS --ckpt $M14 --tag mc14 --osm_town osm_nishioi || exit 1
$NS --ckpt $M14 --tag mc14 --stop_at_goal --conditions route map all || exit 1
echo NAV1_BASELINE_DONE

# ---- 1. data
TP="--town_style twophase --jam_fixes 1"
SUB="--town_style suburban --jam_fixes 1"
OSM="--osm_towns osm_sapporo_n osm_sapporo_e osm_sapporo_s --jam_fixes 1 --ego_cross_rate 0.3 --ego_patience 3"
N="--route_input 1 --nav_prob 0.7 --map_guide 0.3 --map_error shift=3,drop=0.05"
col() {   # col NAME ARGS...: collect.py into data/NAME, once
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py $R "$@" --out data/$n || return 1
  touch data/$n/.done
}
col mc_nav_expert $TP $N --frames 30000 --workers 10 --seed 3201 || exit 1
col mc_nav_sub_expert $SUB $N --frames 10000 --workers 10 --seed 3202 || exit 1
col mc_nav_osm_expert $OSM $N --episodes_per_town 2 --frames 15000 --workers 10 --seed 3203 || exit 1
col mc_nav_kv_expert $TP $N --renderer keiview --episodes_per_town 3 --frames 8000 --workers 3 --seed 3204 || exit 1
echo NAV1_COLLECT_DONE

# ---- 2. nav1
# mc14's sets and weights (round13.sh)
D="data/mc_expert_half_half_half data/mc_ped_half data/mc_tp_expert_half_half"
D="$D data/mc_tp2_expert_half_half data/mc_v_expert_half data/mc_osm_expert_half_half"
D="$D data/mc_osm_y_expert_half data/mc_ped_dagger_mc2_half data/mc_vped_dagger_mc2_half"
D="$D data/mc_fl_dagger_mc2_half data/mc_fl_tp_dagger_mc2_half_half data/mc_tp3_dagger_mc2_half_half"
D="$D data/mc_ped_dagger_mc3_half data/mc_vped_dagger_mc3_half data/mc_tp3_dagger_mc3_half"
D="$D data/mc_osm_dagger_mc3_half_half data/mc_osm_y_dagger_mc3_half_half data/mc_osm_dagger_mc4_half_half"
D="$D data/mc_osm_y_dagger_mc4_half_half data/mc_osm_dagger_mc5b_half data/mc_osm_y_dagger_mc5b_half"
D="$D data/mc_osm_dagger_mc6_half data/mc_osm_y_dagger_mc6_half data/mc_osm_dagger_mc7"
D="$D data/mc_osm_y_dagger_mc7 data/mc_tp_dagger_mc7_half data/mc_kv_expert_half data/mc_tp_kv_expert_half"
D="$D data/mc_kv_dagger_mc2_half_half data/mc_osm_kv_dagger_mc2_half data/mc_osm_kv2_dagger_mc2_half"
D="$D data/mc_kv_dagger_mc3_half data/mc_osm_kv_dagger_mc3_half_half data/mc_osm_kv2_dagger_mc3_half_half"
D="$D data/mc_osm_kv_dagger_mc4_half_half data/mc_osm_kv_dagger_mc5b_half_half"
D="$D data/mc_osm_kv_dagger_mc6_half_half data/mc_osm_kv_dagger_mc7 data/mc_sub_kv_dagger_mc8_f_half"
D="$D data/mc_sub_dagger_mc8_f_half data/mc_sub_d_dagger_mc8_half data/mc_ramp_kv_dagger_mc9_half"
D="$D data/mc_ramp_dagger_mc9 data/mc_ramp_d_dagger_mc9 data/mc_tp_kv_dagger_mc10 data/mc_tp_dagger_mc10"
D="$D data/mc_tp3_dagger_mc10 data/mc_sub_dagger_mc10"
W="--dir_weight data/mc_ped_half=2 data/mc_tp2_expert_half_half=2 data/mc_osm_expert_half_half=1.5"
W="$W data/mc_osm_y_expert_half=1.5 data/mc_ped_dagger_mc2_half=2 data/mc_vped_dagger_mc2_half=2"
W="$W data/mc_fl_dagger_mc2_half=2 data/mc_fl_tp_dagger_mc2_half_half=3 data/mc_tp3_dagger_mc2_half_half=3"
W="$W data/mc_tp_kv_expert_half=2 data/mc_kv_dagger_mc2_half_half=2 data/mc_osm_kv_dagger_mc2_half=1.5"
W="$W data/mc_osm_kv2_dagger_mc2_half=1.5 data/mc_ped_dagger_mc3_half=2 data/mc_vped_dagger_mc3_half=2"
W="$W data/mc_tp3_dagger_mc3_half=3 data/mc_osm_dagger_mc3_half_half=1.5"
W="$W data/mc_osm_y_dagger_mc3_half_half=1.5 data/mc_kv_dagger_mc3_half=2"
W="$W data/mc_osm_kv_dagger_mc3_half_half=2 data/mc_osm_kv2_dagger_mc3_half_half=2"
W="$W data/mc_osm_dagger_mc4_half_half=1.5 data/mc_osm_y_dagger_mc4_half_half=1.5"
W="$W data/mc_osm_kv_dagger_mc4_half_half=2 data/mc_osm_dagger_mc5b_half=1.5"
W="$W data/mc_osm_y_dagger_mc5b_half=1.5 data/mc_osm_kv_dagger_mc5b_half_half=2"
W="$W data/mc_osm_dagger_mc6_half=1.5 data/mc_osm_y_dagger_mc6_half=1.5"
W="$W data/mc_osm_kv_dagger_mc6_half_half=2 data/mc_osm_dagger_mc7=2 data/mc_osm_y_dagger_mc7=2"
W="$W data/mc_tp_dagger_mc7_half=2 data/mc_osm_kv_dagger_mc7=3 data/mc_sub_kv_dagger_mc8_f_half=3"
W="$W data/mc_sub_dagger_mc8_f_half=3 data/mc_sub_d_dagger_mc8_half=2 data/mc_ramp_kv_dagger_mc9_half=3"
W="$W data/mc_ramp_dagger_mc9=3 data/mc_ramp_d_dagger_mc9=2 data/mc_tp_kv_dagger_mc10=3"
W="$W data/mc_tp_dagger_mc10=3 data/mc_tp3_dagger_mc10=2 data/mc_sub_dagger_mc10=2"
D="$D data/mc_guard_expert data/mc_guard_kv_expert data/mc_guard_dagger_mc11"
W="$W data/mc_guard_expert=1 data/mc_guard_kv_expert=1 data/mc_guard_dagger_mc11=1"
D="$D data/mc_cw_expert data/mc_cw_sub_expert data/mc_cw_dagger_mc12 data/mc_cw_sub_dagger_mc12 data/mc_cw_kv_expert"
W="$W data/mc_cw_expert=2 data/mc_cw_sub_expert=2 data/mc_cw_dagger_mc12=2 data/mc_cw_sub_dagger_mc12=2"
W="$W data/mc_cw_kv_expert=2"
D="$D data/mc_bj_expert data/mc_bj_dagger_mc12 data/mc_bj_kv_expert"
W="$W data/mc_bj_expert=2 data/mc_bj_dagger_mc12=2 data/mc_bj_kv_expert=2"
D="$D data/mc_bk_expert data/mc_bk_sub_expert data/mc_bk_dagger_mc12 data/mc_bk_sub_dagger_mc12 data/mc_bk_kv_expert"
W="$W data/mc_bk_expert=1 data/mc_bk_sub_expert=1 data/mc_bk_dagger_mc12=1 data/mc_bk_sub_dagger_mc12=1"
W="$W data/mc_bk_kv_expert=1"
D="$D data/mc_pk_expert data/mc_pk_rt_expert data/mc_pk_sub_expert data/mc_pk_dagger_mc13 data/mc_pk_rt_dagger_mc13"
D="$D data/mc_pk_kv_expert"
W="$W data/mc_pk_expert=2 data/mc_pk_rt_expert=2 data/mc_pk_sub_expert=2 data/mc_pk_dagger_mc13=2"
W="$W data/mc_pk_rt_dagger_mc13=2 data/mc_pk_kv_expert=2"
# this round's sets
D="$D data/mc_nav_expert data/mc_nav_sub_expert data/mc_nav_osm_expert data/mc_nav_kv_expert"
W="$W data/mc_nav_expert=2 data/mc_nav_sub_expert=2 data/mc_nav_osm_expert=2 data/mc_nav_kv_expert=2"
T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --route_input --aux_weight 0.5"
T="$T --workers 8 --kv_weight 2 --dagger_weight 2"
[ $MMAP = 1 ] && T="$T --mmap"
ls -d $D >/dev/null || exit 1
[ -f runs/keipilot_nav1/last.pt ] || uv run scripts/train.py --data $D --init $M14 --out runs/keipilot_nav1 --epochs 3 \
    --samples_per_epoch 200000 $T $W || exit 1
echo NAV1_TRAIN_DONE

# ---- 3. nav1's DAgger -> nav2
M1=runs/keipilot_nav1/last.pt
G="--mode dagger --ckpt $M1 --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
col mc_nav_dagger_nav1 $TP $N $G --frames 15000 --workers 6 --seed 3205 || exit 1
col mc_nav_osm_dagger_nav1 $OSM $N $G --episodes_per_town 2 --frames 10000 --workers 6 --seed 3206 || exit 1
D="$D data/mc_nav_dagger_nav1 data/mc_nav_osm_dagger_nav1"
W="$W data/mc_nav_dagger_nav1=2 data/mc_nav_osm_dagger_nav1=2"
[ -f runs/keipilot_nav2/last.pt ] || uv run scripts/train.py --data $D --init $M1 --out runs/keipilot_nav2 --epochs 3 \
    --samples_per_epoch 200000 $T $W || exit 1
echo NAV2_TRAIN_DONE

# ---- 4. evaluation
for n in nav1 nav2; do
  M=runs/keipilot_$n/last.pt
  $NS --ckpt $M --tag $n --stop_at_goal || exit 1
  $NS --ckpt $M --tag $n --stop_at_goal --osm_town osm_nishioi || exit 1
  $NS --ckpt $M --tag $n --conditions route map all || exit 1
  TAG=keipilot_${n}_hold_red_yh_4_1_3.5_4_0.5_0.5_10
  E="uv run scripts/evaluate.py --agent model --ckpt $M $L --workers 6"
  for s in test long3c suburban parked crosswalks; do
    [ -f runs/eval/${TAG}_$s.json ] || $E --suite $s || exit 1
  done
  f=runs/eval/osm_sapporo/${TAG}_pat3
  [ -f $f.json ] || $E --osm_town osm_sapporo --routes 20 --ego_patience 3 --out $f.json || exit 1
  echo NAV_EVAL_${n}_DONE
done
# ---- 5. both for the browser (web/src/pilot.js gives a model with the 'route' input the route ahead and stops it at
# the destination: ?pilot=mc&model=models/keipilot_nav2.onnx; docs/navigation.md 6.5)
for n in nav1 nav2; do
  [ -f web/models/keipilot_$n.onnx ] || uv run --with onnx --with onnxruntime scripts/export_onnx.py \
      runs/keipilot_$n/last.pt web/models/keipilot_$n.onnx || exit 1
done
echo NAV_ROUND1_DONE
