#!/bin/bash
# Navigation P4 on the PC with the GPU (docs/learned_map.md 10-12): the ground the car sees from the rig's cameras
# (P4c), and the driving model's tables of P4a and P4b. How to run it and what to send back: gpu_runs.md (next to this).
#   bash docs/learned_map/p4c.sh smoke      # ~30 min: the tests that need KeiView or mc14, then 2 routes of each kind
#   bash docs/learned_map/p4c.sh walk       # 1. without driving (scripts/guide_walk.py)
#   bash docs/learned_map/p4c.sh drive      # 2. driving in KeiSim's renderer (scripts/navmap_suite.py)
#   bash docs/learned_map/p4c.sh drive_kv   # 3. driving in KeiView
# 1. P4a's and P4b's no-driving tables (the fused guidance; the memory with the same trips again) with the ground from
#    KeiView's true labels and depth (truth, ..._lmtruthkv) and from mc14d's seg and depth of KeiView's images (model,
#    ..._lmmodel), on the nav suite, Sapporo and Nishioi. No traffic (the static town). The oracle's and KeiSim's own
#    labels' tables (..._lmtruth) are in runs/eval/navmap already.
# 2. The driving model (MODEL, default mc16) on the map-error suite in KeiSim's renderer, the nav suite and Nishioi:
#    the map's guidance (P2, with the world route's as the yardstick), the fused guidance from the oracle (P4a), and
#    fused with what other cars learnt (P4b: guide_walk.py --save_memory writes the fleet's memories first, into
#    runs/p4c_memory, not kept). Fewer map conditions than the suite's 11 (C below), to fit in about half a day.
# 3. The same model in KeiView on Nishioi (KV_TOWNS="nav osm_nishioi" for both): the map's guidance, fused from the
#    oracle, from KeiView's true labels and depth, and from mc14d (tag <model>kv). Traffic hides the road from the
#    cameras here, not from the oracle. Only the clean map, shift10, drop20 and Nishioi's OpenStreetMap map.
# A route-input model (MODEL=runs/keipilot_nav2/last.pt, or a later round's) stops at the destination (--stop_at_goal).
# Needs the code with localmap.cell_of (PR #90: the grid read where Raster.fill puts its cells), KeiView (npm install
# in web/, Chrome with the GPU), ReconView's mc14d (runs/keipilot_mc14d/last.pt, docs/recon/s2.sh) and the model.
# Written without a GPU or Node.js: guide_walk.py --local_map truth ran with KeiSim's renderer only; KeiView's views
# and the model's were tried with stand-ins (tests/test_camera_map.py test_keiview_views, test_env_guide_fused_with_
# the_cameras; tests/test_depth.py test_forward_ground). Every step skips what is already there.
case "$1" in smoke|walk|drive|drive_kv) ;; *) echo "usage: bash docs/learned_map/p4c.sh smoke | walk | drive | drive_kv"; exit 1;; esac
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q "def cell_of" keisim/localmap.py || { echo "not the code with localmap.cell_of (PR #90)"; exit 1; }
G=runs/keipilot_mc14d/last.pt
[ -f $G ] || { echo "$G (ReconView S2, docs/recon/s2.sh) is missing"; exit 1; }
M=${MODEL:-runs/keipilot_mc16/last.pt}
[ -f $M ] || { echo "$M is missing (MODEL=...)"; exit 1; }
TAG=$(basename "$(dirname $M)" | sed 's/^keipilot_//')
S=$(uv run python -c "import sys; from keipilot.agent import load_model; \
print('--stop_at_goal' if getattr(load_model(sys.argv[1], 'cpu'), 'route_input', False) else '')" $M) || exit 1
W=${WORKERS:-6}
KW=${KV_WORKERS:-3}
L="--brake_hold --red_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
C="map shift5 shift10 drop20 oneway20 all"
CK="map shift10 drop20"
osm() { [ $1 = nav ] || echo "--osm_town $1"; }
osm_c() { [ $1 = nav ] || echo osm; }

case "$1" in
smoke)
    uv run python -m pytest -q tests/test_camera_map.py tests/test_depth.py tests/test_fusion.py || exit 1
    SM=runs/p4c_smoke
    GS="uv run scripts/guide_walk.py --osm_town osm_nishioi --routes 2 --conditions map drop20 --guides fused --workers 2"
    GS="$GS --renderer keiview"
    $GS --local_map truth --out $SM/walk_truthkv || exit 1
    $GS --local_map model --ckpt $G --out $SM/walk_model || exit 1
    rm -rf runs/eval/navmap/p4csmoke_*
    NS="uv run scripts/navmap_suite.py --agent model --ckpt $M --tag p4csmoke $L $S --workers 2 --osm_town osm_nishioi"
    NS="$NS --routes 2 --conditions map"
    $NS --guide fused || exit 1
    $NS --guide fused --renderer keiview --local_map model --ground_ckpt $G || exit 1
    mkdir -p $SM && rm -rf $SM/drive && mkdir $SM/drive && mv runs/eval/navmap/p4csmoke_* $SM/drive/ || exit 1
    cat $SM/walk_truthkv/table.md $SM/walk_model/table.md $SM/drive/*/table.md
    echo P4C_SMOKE_DONE
    ;;
walk)
    GW="uv run scripts/guide_walk.py --workers $W --renderer keiview"
    for T in nav osm_sapporo osm_nishioi; do
        F=runs/eval/navmap/walk_$T
        [ -f ${F}_lmtruthkv/table.md ] || $GW $(osm $T) --guides fused --local_map truth || exit 1
        [ -f ${F}_lmmodel/table.md ] || $GW $(osm $T) --guides fused --local_map model --ckpt $G || exit 1
        [ -f ${F}_memory_lmtruthkv/table.md ] || $GW $(osm $T) --guides memory --again --local_map truth || exit 1
        [ -f ${F}_memory_lmmodel/table.md ] || $GW $(osm $T) --guides memory --again --local_map model --ckpt $G \
            || exit 1
    done
    echo P4C_WALK_DONE
    ;;
drive)
    for T in nav osm_nishioi; do
        MEM=runs/p4c_memory/walk_$T
        [ -f $MEM/.done ] || { uv run scripts/guide_walk.py $(osm $T) --guides memory --save_memory --conditions $C \
            $(osm_c $T) --workers $W --out $MEM && touch $MEM/.done; } || exit 1
        NS="uv run scripts/navmap_suite.py --agent model --ckpt $M --tag $TAG $L $S --workers $W $(osm $T)"
        $NS --conditions route $C $(osm_c $T) || exit 1
        $NS --conditions $C $(osm_c $T) --guide fused || exit 1
        $NS --conditions $C $(osm_c $T) --guide fused --memory_dir $MEM/memory || exit 1
    done
    echo P4C_DRIVE_DONE
    ;;
drive_kv)
    for T in ${KV_TOWNS:-osm_nishioi}; do
        NK="uv run scripts/navmap_suite.py --agent model --ckpt $M --tag ${TAG}kv $L $S --workers $KW --renderer keiview"
        NK="$NK $(osm $T) --conditions $CK $(osm_c $T)"
        $NK || exit 1
        $NK --guide fused || exit 1
        $NK --guide fused --local_map truth || exit 1
        $NK --guide fused --local_map model --ground_ckpt $G || exit 1
    done
    echo P4C_DRIVE_KV_DONE
    ;;
*)
    echo "usage: bash docs/learned_map/p4c.sh smoke | walk | drive | drive_kv"; exit 1
    ;;
esac
