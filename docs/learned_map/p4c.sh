#!/bin/bash
# Navigation P4c (docs/learned_map.md 12): the ground the car sees, from the rig's cameras, on the PC with the GPU.
# Needs the code of navigation P4c (guide_walk.py / evaluate.py / navmap_suite.py --local_map), KeiView (Node.js,
# Chrome with the GPU) and ReconView's mc14d (runs/keipilot_mc14d/last.pt: mc14 with the depth head, docs/recon/s2.sh).
# 1. Without driving (scripts/guide_walk.py, P4a's and P4b's tables): the fused guidance, and the memory with the same
#    trips again, with the ground from KeiView's true labels and depth (truth, ..._lmtruthkv) and from mc14d's seg and
#    depth of KeiView's images (model, ..._lmmodel), on the nav suite, Sapporo and Nishioi. No traffic (the static
#    town). The oracle's (P4a, P4b) and KeiSim's own labels' (..._lmtruth, measured where P4c was written) are in
#    runs/eval/navmap already. About the KeiSim run's time on 6 workers, if KeiView draws a rig in ~15 ms.
# 2. Driving (scripts/navmap_suite.py --guide fused --stop_at_goal, as nav1.sh step 4): the route-input model (nav2,
#    else nav1, else mc14) in KeiView, the ground from the oracle, KeiView's truth and mc14d, on the nav suite and
#    Nishioi (tag <model>kv: these run in KeiView, the earlier suites in KeiSim's renderer). Traffic hides the road
#    from the cameras here, not from the oracle.
# Written without a GPU or Node.js: guide_walk.py --local_map truth ran with KeiSim's renderer only; KeiView's views
# and the model's were tried with stand-ins (tests/test_camera_map.py test_keiview_views, test_env_guide_fused_with_
# the_cameras; tests/test_depth.py test_forward_ground). Every step skips what is already there.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--local_map" scripts/guide_walk.py && grep -q -- "--local_map" scripts/navmap_suite.py \
    || { echo "not the code of navigation P4c"; exit 1; }
G=runs/keipilot_mc14d/last.pt
[ -f $G ] || { echo "$G (ReconView S2, docs/recon/s2.sh) is missing"; exit 1; }
W=${WORKERS:-6}
GW="uv run scripts/guide_walk.py --workers $W --renderer keiview"

# ---- 1. without driving
for T in nav osm_sapporo osm_nishioi; do
    O=$([ $T = nav ] || echo "--osm_town $T")
    F=runs/eval/navmap/walk_$T
    [ -f ${F}_lmtruthkv/table.md ] || $GW $O --guides fused --local_map truth || exit 1
    [ -f ${F}_lmmodel/table.md ] || $GW $O --guides fused --local_map model --ckpt $G || exit 1
    [ -f ${F}_memory_lmtruthkv/table.md ] || $GW $O --guides memory --again --local_map truth || exit 1
    [ -f ${F}_memory_lmmodel/table.md ] || $GW $O --guides memory --again --local_map model --ckpt $G || exit 1
done

# ---- 2. driving
M=runs/keipilot_nav2/last.pt
[ -f $M ] || M=runs/keipilot_nav1/last.pt
[ -f $M ] || M=runs/keipilot_mc14/last.pt
TAG=$(basename "$(dirname $M)" | sed 's/^keipilot_//')kv
L="--brake_hold --red_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
NS="uv run scripts/navmap_suite.py --agent model --ckpt $M --tag $TAG $L --workers $W --guide fused --stop_at_goal"
for O in "" "--osm_town osm_nishioi"; do
    $NS $O --renderer keiview || exit 1
    $NS $O --local_map truth --renderer keiview || exit 1
    $NS $O --local_map model --ground_ckpt $G --renderer keiview || exit 1
done
