"""Guidance from a map along the routes, without driving: the yardstick of navigation P2 and P4 (docs/navigation.md 7,
docs/learned_map.md 6).

  python scripts/guide_walk.py                                    # the nav suite, every map condition, map and fused
  python scripts/guide_walk.py --conditions map shift10 drop20 --guides map fused --workers 4
  python scripts/guide_walk.py --osm_town osm_nishioi             # a real town (and its OpenStreetMap map: osm)

For each condition (the maps of scripts/navmap_suite.py) and guidance ("map": keisim/guidance.py MapGuidance, what
KeiEnv guide="map" gives; "fused": keisim/fusion.py FusedGuidance with an oracle LocalMap, guide="fused"), the routes
of the nav suite (or --routes of --route_length m in a real town, episodes 100..) are planned on the map as KeiEnv
plans them, and walked a metre at a time along the world's route (fusion.walk: no driving, no traffic; "fused"
replans where it finds an exit the world does not have). The table compares each guidance with the world route's:

- tp: how far the target point is (mean, 95th percentile, m) and the angle between the two seen from the car (95th);
- cmd: the share of the time the command differs, and (near) of the time within 30 m of a junction with a choice;
- pts: the mean distance (m) of the route ahead (the 10 points of the route input) from the world route's;
- goal: m off in the distance to the destination; offset (fused): m off in the map's offset at the car;
- length: the route driven over the trip's on the town's own lanes; found, replans: what the fusion found and acted on.

Written to runs/eval/navmap/walk_<nav or the town>/table.md and results.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from navmap_suite import CONDITIONS  # noqa: E402

NAV_JOBS = [(t, 9990 + e) for t in range(1010, 1020) for e in range(2)]     # evaluate.py's nav suite
KEYS = ("tp", "angle", "cmd", "near", "pts", "goal", "offset")
_TOWNS = {}


def condition_map(name):
    """(nav_map, map_error or None) of a scripts/navmap_suite.py condition."""
    a = CONDITIONS[name]
    return a[a.index("--nav_map") + 1], (a[a.index("--map_error") + 1] if "--map_error" in a else None)


def _town(town, bbox):
    if town not in _TOWNS:
        if isinstance(town, str):
            from keisim.realworld import osm_town
            _TOWNS[town] = osm_town(tuple(bbox), cache=f"data/osm/{town}.json", name=town)
        else:
            from keisim.config import town_config
            from keisim.roadnet import Town
            _TOWNS[town] = Town(town, town_config("twophase"))
    return _TOWNS[town]


def run(job):
    cond, guide, town_id, ep, length, bbox = job
    import cv2
    cv2.setNumThreads(1)
    from keisim.fusion import walk
    from keisim.navigation import nav_map_of, trip_route
    town = _town(town_id, bbox)
    kind, err = condition_map(cond)
    m = nav_map_of(town, kind, err, 0)
    trip, nr, mt = trip_route(town, np.random.default_rng(ep), length, nav=m)
    if nr is None:
        return {"cond": cond, "guide": guide, "town": town_id, "ep": ep, "no_route": True}
    w = walk(town, nr, mt, guide)
    return {"cond": cond, "guide": guide, "town": town_id, "ep": ep, "no_route": False,
            "rows": np.stack([w[k].astype(float) for k in KEYS], -1).tolist(),
            "length_ratio": w["length"] / max(trip.length, 1e-6), "found": w["found"], "replans": w["replans"]}


def summarize(results):
    out = {}
    for r in results:
        out.setdefault((r["cond"], r["guide"]), []).append(r)
    table = {}
    for (cond, guide), rs in out.items():
        ok = [r for r in rs if not r["no_route"]]
        a = np.concatenate([np.asarray(r["rows"], float) for r in ok]) if ok else np.zeros((0, len(KEYS)))
        col = {k: a[:, i] for i, k in enumerate(KEYS)}
        near = col["near"] > 0
        table[f"{cond}/{guide}"] = {
            "routes": len(rs), "no_route": sum(r["no_route"] for r in rs),
            "length_ratio": round(float(np.mean([r["length_ratio"] for r in ok])), 3) if ok else None,
            "tp_mean": round(float(col["tp"].mean()), 2), "tp_p95": round(float(np.percentile(col["tp"], 95)), 2),
            "angle_p95": round(float(np.percentile(col["angle"], 95)), 2),
            "cmd": round(float(col["cmd"].mean()), 4),
            "cmd_near": round(float(col["cmd"][near].mean()), 4) if near.any() else None,
            "pts": round(float(col["pts"].mean()), 2), "goal": round(float(col["goal"].mean()), 2),
            "offset": round(float(col["offset"].mean()), 2) if guide == "fused" else None,
            "found_junctions": sum(sum(f["kind"] == "junction" for f in r["found"]) for r in ok),
            "found_no_exit": sum(sum(f["kind"] == "no_exit" for f in r["found"]) for r in ok),
            "replans": sum(len(r["replans"]) for r in ok)}
    return table


def report(table, conds, guides):
    head = ["condition", "guide", "no route", "length ×", "tp m", "tp p95", "angle p95 °", "cmd %", "cmd near %",
            "pts m", "goal m", "offset m", "junctions found", "no exit found", "replans"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    cell = lambda v, f="{:.2f}": "–" if v is None else f.format(v)          # noqa: E731
    for c in conds:
        for g in guides:
            t = table.get(f"{c}/{g}")
            if t is None:
                continue
            lines.append("| " + " | ".join([
                c, g, str(t["no_route"]), cell(t["length_ratio"], "{:.3f}"), cell(t["tp_mean"], "{:.1f}"),
                cell(t["tp_p95"], "{:.1f}"), cell(t["angle_p95"], "{:.1f}"), cell(100 * t["cmd"], "{:.1f}"),
                cell(None if t["cmd_near"] is None else 100 * t["cmd_near"], "{:.1f}"), cell(t["pts"]),
                cell(t["goal"], "{:.1f}"), cell(t["offset"]), str(t["found_junctions"]), str(t["found_no_exit"]),
                str(t["replans"])]) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", nargs="+", default=None, choices=[c for c in CONDITIONS if c != "route"])
    ap.add_argument("--guides", nargs="+", default=["map", "fused"], choices=["map", "fused"])
    ap.add_argument("--osm_town", default=None)
    ap.add_argument("--routes", type=int, default=20)
    ap.add_argument("--route_length", type=float, default=800.0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=None, help="folder (default runs/eval/navmap/walk_<nav or the town>)")
    args = ap.parse_args()
    conds = args.conditions or [c for c in CONDITIONS if c not in ("route", "osm")] + (["osm"] if args.osm_town else [])
    if "osm" in conds and not args.osm_town:
        ap.error("condition osm is for --osm_town")
    bbox = None
    if args.osm_town:
        from keisim.realworld import OSM_BOXES
        bbox = OSM_BOXES[args.osm_town]
        trips, length = [(args.osm_town, 100 + e) for e in range(args.routes)], args.route_length
    else:
        trips, length = NAV_JOBS, 1200.0
    jobs = [(c, g, t, ep, length, bbox) for c in conds for g in args.guides for t, ep in trips]
    t0 = time.time()
    with Pool(args.workers) as pool:
        results = pool.map(run, jobs, chunksize=1)
    table = summarize(results)
    text = report(table, conds, args.guides)
    folder = args.out or os.path.join("runs", "eval", "navmap", f"walk_{args.osm_town or 'nav'}")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "table.md"), "w") as f:
        f.write(text)
    with open(os.path.join(folder, "results.json"), "w") as f:
        json.dump({"table": table, "routes": [{k: v for k, v in r.items() if k != "rows"} for r in results]}, f,
                  indent=1, default=str)
    print(text, end="")
    print(f"saved {folder}/table.md ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
