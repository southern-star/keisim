#!/usr/bin/env bash
# KeiPilot Mc v0.13.0 (mc16) on KeiView's 150 routes (the "KeiView の計" of the README: long3c, long3c dense,
# suburban, ramp_routes, Sapporo episodes 100 / 200 / 300) with the road looks the model was not trained on:
#   pave  the kind of pavement of each road (web/src/world/pavement.js; --keiview_roads pave)
#   wet   wet roads after the rain (web/src/world/wetroad.js; --keiview_wet 1)
#   both  the two together
# against the committed plain results (runs/eval/keipilot_mc16_..._keiview*.json). Each run is the committed run's
# command with only the look added. Runs already done are skipped, so the script can be stopped and started again.
#
#   bash docs/road_looks/run.sh            # check, then pave, wet, both (about 8 h each on an RTX 3060)
#   bash docs/road_looks/run.sh check      # only the check (Sapporo ep 100 plain, about 30 min)
#   LOOKS="wet" bash docs/road_looks/run.sh   # some of the looks
#   uv run python docs/road_looks/table.py     # the table (works with any part done)
#
# Needs runs/keipilot_mc.pt (Release v0.13.0) and the Sapporo town (scripts/import_osm.py, as for the plain runs).
# The check first runs Sapporo episodes 100-119 plain again with today's code and compares them route by route
# with the committed run: when the code still drives those routes the same, the looks can be compared with the
# committed plain results. The script stops if they differ (then re-run plain too: LOOKS="plain pave wet both").
set -u
cd "$(dirname "$0")/../.."
M=${M:-runs/keipilot_mc.pt}
T=keipilot_mc16_hold_red_yh_4_1_3.5_4_0.5_0.5_10
L="--brake_hold --red_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
E="uv run scripts/evaluate.py --agent model --ckpt $M $L --renderer keiview --workers 3"
SAP="--osm_town osm_sapporo --osm_bbox 43.088 141.36 43.097 141.372 --routes 20 --route_length 600 --max_steps 4000 --ego_patience 3"
O=runs/eval/road_looks
mkdir -p $O
[ -f "$M" ] || { echo "no $M: download keipilot_mc.pt from Release v0.13.0"; exit 1; }

look_args() {   # look_args LOOK
  case $1 in
    plain) echo "" ;;
    pave) echo "--keiview_roads pave" ;;
    wet) echo "--keiview_wet 1" ;;
    both) echo "--keiview_roads pave --keiview_wet 1" ;;
  esac
}
run() {   # run OUTFILE ARGS...: skip a run already done
  local f=$1; shift
  [ -f "$f" ] && { echo "done: $f"; return 0; }
  echo "== $f"; $E "$@" --out "$f"
}

# ---- 1. the check: Sapporo episodes 100-119, plain, against the committed run
run $O/check_sapporo_ep100_plain.json $SAP --episode0 100 || exit 1
uv run python - "$O/check_sapporo_ep100_plain.json" "runs/eval/osm_sapporo/${T}_keiview_pat3.json" <<'PY' || exit 1
import json, sys
a, b = (json.load(open(f))["results"] for f in sys.argv[1:])
key = lambda r: (r["episode"], r["status"], round(r["distance"]), [i["type"] for i in r["infractions"]])
diff = [(x["episode"], x["status"], y["status"], round(x["distance"]), round(y["distance"])) for x, y in zip(a, b) if key(x) != key(y)]
print(f"check: {len(a) - len(diff)} of {len(a)} routes as committed")
for d in diff: print("  ep %d: now %s, committed %s (%d m / %d m)" % d)
sys.exit(1 if diff else 0)
PY
echo CHECK_DONE
[ "${1:-}" = check ] && exit 0

# ---- 2. the looks
for look in ${LOOKS:-pave wet both}; do
  A=$(look_args $look)
  for s in long3c suburban; do run $O/${look}_${s}.json --suite $s $A || exit 1; done
  run $O/${look}_long3c_dense.json --suite long3c --dense $A || exit 1
  run $O/${look}_ramp_routes.json --suite ramp_routes $A || exit 1
  for ep in 100 200 300; do run $O/${look}_sapporo_ep${ep}.json $SAP --episode0 $ep $A || exit 1; done
  echo "LOOK_${look}_DONE"
done
