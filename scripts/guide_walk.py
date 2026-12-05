"""Guidance from a map along the routes, without driving: the yardstick of navigation P2 and P4 (docs/navigation.md 7,
docs/learned_map.md 6).

  python scripts/guide_walk.py                                    # the nav suite, every map condition, map and fused
  python scripts/guide_walk.py --conditions map shift10 drop20 --guides map fused --workers 4
  python scripts/guide_walk.py --osm_town osm_nishioi             # a real town (and its OpenStreetMap map: osm)
  python scripts/guide_walk.py --memory                           # ... and "memory": with what other cars learnt (P4b)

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

--memory (navigation P4b, keisim/memory.py) adds the guidance "memory": in each town and condition, --fleet drives of
--fleet_length m (random routes on the town's lanes: other cars, wherever they went) are remembered on the map
(memory.learn_drive), then the trips are planned on the map with that put in (LearnedNavMap) and walked with the
fused guidance one after another, each remembering what it found for the next. --again adds "again": the same trips
once more after that, with all they found remembered (a road driven again: what a commute gets from the memory).
--save_memory writes the fleet's memories to <folder>/memory/<condition>_<town>.json (for evaluate.py --map_memory,
navmap_suite.py --memory_dir).

--local_map truth | model (navigation P4c, keisim/localmap.py CameraLocalMap) builds the ground the car sees (fused,
memory, again, and the fleet's) from the wide_narrow rig's cameras at the keyframes instead of the oracle: "truth" their
true labels (--renderer keisim: KeiSim's own renderer, on its flat ground, no depth; keiview: KeiView's labels and
depth, Node.js and Chrome), "model" a model's seg and depth of KeiView's images (--ckpt: one with the depth head, e.g.
mc14d). No traffic: the views are of the static town. Into ..._lmtruth (keiview: ..._lmtruthkv) / ..._lmmodel.
--wide_see M: the wide camera's labels only up to M m by their depth (a model's far ground is poor; docs/learned_map.md
4.1), into ..._wide<M>. results.json has, per route, where the fusion forgot the map's offset ('forgot').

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


_VIEWS = {}


def local_map(town, lm):
    """A new LocalMap of town for --local_map lm = (kind, renderer, ckpt, wide_see): None for the oracle (fusion.walk's
    and learn_drive's own); otherwise a CameraLocalMap on the wide_narrow rig's views of the static town (wide_see: the
    wide camera's only up to that far, localmap.cut_far)."""
    kind, renderer, ckpt, wide_see = lm
    if kind == "oracle":
        return None
    from keisim.config import CAMERA_RIGS
    from keisim.localmap import CameraLocalMap, cut_far, empty_scene, keiview_views, model_views, sim_views
    cams = CAMERA_RIGS["wide_narrow"]
    key = (id(town), lm)
    if key not in _VIEWS:
        scene = empty_scene(town)
        if renderer == "keisim":
            from keisim.render.camera import StaticScene
            from keisim.render.maptex import MapTexture
            from keisim.render.rig import make_renderer
            tex, static = MapTexture(town), StaticScene(town)
            _VIEWS[key] = sim_views([make_renderer(town, tex, static, c) for c in cams], scene)
        else:
            if "kv" not in _VIEWS:
                from keisim.render.keiview import KeiViewRenderer
                _VIEWS["kv"] = KeiViewRenderer(cams[0], cameras=cams)
            kv = _VIEWS["kv"]

            def load():                         # one KeiView per worker: the town it draws, set before each view
                if town.name != str(town.seed):      # a real town (keisim/realworld.py)
                    kv.load_town(town)
                else:
                    from keisim.config import town_config
                    kv.load_town(town.seed, town_config("twophase"))
            if kind == "truth":
                views = keiview_views(kv, cams, scene)
            else:
                if "ground" not in _VIEWS:
                    from keipilot.agent import KeiPilotAgent
                    _VIEWS["ground"] = KeiPilotAgent(ckpt).ground
                views = model_views(_VIEWS["ground"], cams,
                                    lambda pose: [rgb for rgb, _ in kv.render_rig(pose, scene, 0.0, want_seg=False)])
            _VIEWS[key] = lambda pose, views=views: (load(), views(pose))[1]
        if wide_see is not None:
            _VIEWS[key] = cut_far(_VIEWS[key], {"wide": wide_see})
    return CameraLocalMap(town, _VIEWS[key])


def run(job):
    cond, guide, town_id, ep, length, bbox, lm = job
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
    w = walk(town, nr, mt, guide, local_map=local_map(town, lm) if guide == "fused" else None)
    return {"cond": cond, "guide": guide, "town": town_id, "ep": ep, "no_route": False,
            "rows": np.stack([w[k].astype(float) for k in KEYS], -1).tolist(),
            "length_ratio": w["length"] / max(trip.length, 1e-6), "found": w["found"], "replans": w["replans"],
            "forgot": w["forgot"]}


def run_memory(job):
    cond, town_id, eps, length, bbox, fleet, fleet_len, mem_dir, again, lmk = job
    import zlib

    import cv2
    cv2.setNumThreads(1)
    from keisim.fusion import walk
    from keisim.memory import LearnedNavMap, MapMemory, learn_drive, trip_start
    from keisim.navigation import nav_map_of, trip_route
    from keisim.route import random_route
    town = _town(town_id, bbox)
    kind, err = condition_map(cond)
    m = nav_map_of(town, kind, err, 0)
    mem = MapMemory(str(town.name))
    rng = np.random.default_rng([77, zlib.crc32(str(town.name).encode())])
    for _ in range(fleet):
        learn_drive(town, m, random_route(town, rng, fleet_len), mem, local_map=local_map(town, lmk))
    if mem_dir:
        os.makedirs(mem_dir, exist_ok=True)
        mem.save(os.path.join(mem_dir, f"{cond}_{town.name}.json"))
    fleet_summary = mem.summary()
    out = []
    for guide in ["memory"] + (["again"] if again else []):
        for ep in eps:
            trip, nr, mt = trip_route(town, np.random.default_rng(ep), length, nav=m)
            lm = LearnedNavMap(mt, mem) if trip is not None else None
            nr2 = lm.plan(trip_start(trip), trip.goal) if lm is not None else None
            base = {"cond": cond, "guide": guide, "town": town_id, "ep": ep, "fleet": fleet_summary}
            if nr2 is None:
                out.append({**base, "no_route": True})
                continue
            w = walk(town, nr2, lm, "fused", memory=mem, local_map=local_map(town, lmk))
            out.append({**base, "no_route": False, "rows": np.stack([w[k].astype(float) for k in KEYS], -1).tolist(),
                        "length_ratio": w["length"] / max(trip.length, 1e-6), "found": w["found"],
                        "replans": w["replans"], "forgot": w["forgot"], "events": len(nr2.events),
                        "learned": {"roads_added": lm.roads_added, "two_way_made": lm.two_way_made,
                                    "bans": len(lm.memory_bans)}})
    return out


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
            "offset": round(float(col["offset"].mean()), 2) if guide in ("fused", "memory", "again") else None,
            "found_junctions": sum(sum(f["kind"] == "junction" for f in r["found"]) for r in ok),
            "found_no_exit": sum(sum(f["kind"] == "no_exit" for f in r["found"]) for r in ok),
            "replans": sum(len(r["replans"]) for r in ok)}
        if guide in ("memory", "again"):
            table[f"{cond}/{guide}"]["mismatches"] = sum(r["events"] for r in ok)
        if guide == "memory":
            table[f"{cond}/{guide}"]["memory"] = {
                k: int(np.sum([r["fleet"][k] for r in {r["town"]: r for r in rs}.values()]))
                for k in ("roads", "two_way", "offsets")}
            table[f"{cond}/{guide}"]["memory"]["roads_added"] = round(float(np.mean([r["learned"]["roads_added"]
                                                                                    for r in ok])), 2) if ok else None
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
    mem = [(c, table[f"{c}/memory"]) for c in conds if f"{c}/memory" in table]
    if mem:
        lines += ["", "| condition | roads the fleet learnt | one-ways driven the other way | offsets kept "
                  "| roads put in a trip's map (mean) | world not followed (memory, again) |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {c} | {t['memory']['roads']} | {t['memory']['two_way']} | {t['memory']['offsets']} "
                  f"| {t['memory']['roads_added']} | {t.get('mismatches', '–')}, "
                  f"{table.get(f'{c}/again', {}).get('mismatches', '–')} |" for c, t in mem]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", nargs="+", default=None, choices=[c for c in CONDITIONS if c != "route"])
    ap.add_argument("--guides", nargs="+", default=None, choices=["map", "fused", "memory"],
                    help="default: map fused (and memory with --memory)")
    ap.add_argument("--memory", action="store_true", help="also the guidance with what other cars learnt (P4b)")
    ap.add_argument("--fleet", type=int, default=None, help="--memory: drives per town (default 10; real towns 20)")
    ap.add_argument("--fleet_length", type=float, default=1000.0)
    ap.add_argument("--save_memory", action="store_true", help="--memory: write the fleet's memories (<folder>/memory)")
    ap.add_argument("--again", action="store_true", help="--memory: the same trips once more (guide 'again')")
    ap.add_argument("--local_map", default="oracle", choices=["oracle", "truth", "model"],
                    help="the ground the car sees (P4c): the oracle, the cameras' true labels, or a model's seg "
                         "and depth")
    ap.add_argument("--renderer", default="keisim", choices=["keisim", "keiview"],
                    help="--local_map truth: KeiSim's own renderer (labels, flat ground) or KeiView (labels and depth)")
    ap.add_argument("--ckpt", default=None, help="--local_map model: a checkpoint with the depth head (e.g. mc14d)")
    ap.add_argument("--wide_see", type=float, default=None, metavar="M",
                    help="--local_map truth | model: the wide camera's labels only up to M m by their depth "
                         "(KeiView's: views with depth; localmap.cut_far); suffix _wide<M>")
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
    if args.local_map == "model" and (args.renderer != "keiview" or not args.ckpt):
        ap.error("--local_map model takes KeiView's images: add --renderer keiview and --ckpt (with the depth head)")
    if args.wide_see is not None and (args.local_map == "oracle" or args.renderer != "keiview"
                                      and args.local_map == "truth"):
        ap.error("--wide_see cuts by depth: --local_map model, or truth with --renderer keiview")
    lmk = (args.local_map, "keiview" if args.local_map == "model" else args.renderer, args.ckpt, args.wide_see)
    lm_tag = "" if args.local_map == "oracle" else \
        f"_lm{args.local_map}" + ("kv" if args.local_map == "truth" and args.renderer == "keiview" else "") + \
        ("" if args.wide_see is None else f"_wide{args.wide_see:g}")
    guides = args.guides or (["map", "fused"] + (["memory"] if args.memory else []))
    folder = args.out or os.path.join("runs", "eval", "navmap", f"walk_{args.osm_town or 'nav'}"
                                      + ("_memory" if "memory" in guides else "") + lm_tag)
    jobs = [(c, g, t, ep, length, bbox, lmk) for c in conds for g in guides if g != "memory" for t, ep in trips]
    by_town = {}
    for t, ep in trips:
        by_town.setdefault(t, []).append(ep)
    fleet = args.fleet if args.fleet is not None else (20 if args.osm_town else 10)
    mem_jobs = [(c, t, eps, length, bbox, fleet, args.fleet_length,
                 os.path.join(folder, "memory") if args.save_memory else None, args.again, lmk)
                for c in conds for t, eps in by_town.items()] if "memory" in guides else []
    t0 = time.time()
    with Pool(args.workers) as pool:
        results = pool.map(run, jobs, chunksize=1)
        results += [r for rs in pool.map(run_memory, mem_jobs, chunksize=1) for r in rs]
    table = summarize(results)
    text = report(table, conds, guides + (["again"] if args.again and "memory" in guides else []))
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
