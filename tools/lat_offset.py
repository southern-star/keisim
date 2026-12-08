#!/usr/bin/env python3
"""The ego's lateral offset from the centre of its lane, by road type: does the driver keep to the left half of a
one-way road, as it would on a two-way road? (docs/report/nishioi-lat-offset.md)

run:    scripts/evaluate.py with the ego's offset logged at every step. evaluate.py itself is not changed: KeiEnv.step
        is wrapped in each worker. Everything is written under OUT (eval.json, steps/, lat/, failures/, run.json),
        nothing to runs/eval or runs/failures. The arguments after OUT are evaluate.py's (not --out, --step_log).
        --res_edge none: the residential roads without their white edge lines (config.ROAD_KINDS["residential"],
        set before the town is built: its paint is laid out then).
        --device mps: the model's device (evaluate.py's agent takes CUDA if there is one and the CPU otherwise, so
        this is how it runs on a Mac's GPU; as KEI_DEVICE of bench/run_script.py, which is read too).
report: the offset (+ = left of the lane centre) by road type, over the steps on road lanes at --vmin m/s or more
        and --end m or more from the lane's ends (the turns of the junctions), then a table of the folders side by
        side. --json FILE saves the numbers.

  python tools/lat_offset.py run OUT [--res_edge none] [--device mps] --agent model --ckpt runs/keipilot_mc.pt \
      --osm_town osm_nishioi ...
  python tools/lat_offset.py report OUT [OUT ...] [--json FILE] [--end 12] [--vmin 2]
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

ENV_OUT, ENV_EDGE, ENV_DEVICE = "KEI_LAT_OUT", "KEI_LAT_RES_EDGE", "KEI_DEVICE"
KEYS = ["t", "s", "v", "lat", "lane", "kind", "road", "local_s", "lane_len"]
_ORIG = None        # evaluate.run_route as it was: set by run() in the parent, found by a spawned worker on its first route
_ROWS = []
_SEEN = {}          # "town": the town of the route being driven (evaluate.py keeps its KeiEnv to itself)


def run_route(job):
    """evaluate.run_route with every step's offset kept (runs in evaluate.py's workers)."""
    global _ORIG
    import evaluate
    from keisim.env import KeiEnv
    if _ORIG is None:                   # a spawned worker imports evaluate afresh, with its own run_route
        _ORIG = evaluate.run_route
    if not getattr(KeiEnv, "_lat_logged", False):
        step0 = KeiEnv.step

        def step(self, action):
            out = step0(self, action)
            town = _SEEN["town"] = self.world.town
            ln = town.lanes[self.route.lane_at(self.s_ego)]
            _ROWS.append((round(float(self.elapsed), 1), round(float(self.s_ego), 2), round(float(self.world.ego.v), 2),
                          round(float(self.lat), 3), int(ln.id), ln.kind, int(ln.road),
                          round(float(self.route.local_s(self.s_ego)), 1), round(float(ln.length), 1)))
            return out

        KeiEnv.step, KeiEnv._lat_logged = step, True
    if os.environ.get(ENV_EDGE):
        from keisim.config import ROAD_KINDS
        ROAD_KINDS["residential"]["edge"] = os.environ[ENV_EDGE]
    (town, ep), args, idx = job
    dev = os.environ.get(ENV_DEVICE)
    if dev and args["agent"] == "model":
        from keipilot.agent import KeiPilotAgent
        if not getattr(KeiPilotAgent, "_lat_device", False):
            init0 = KeiPilotAgent.__init__

            def init(self, ckpt, device=None, *a, **kw):
                init0(self, ckpt, device or dev, *a, **kw)

            KeiPilotAgent.__init__, KeiPilotAgent._lat_device = init, True
    out = os.environ[ENV_OUT]
    _ROWS.clear()
    _SEEN.clear()
    m = _ORIG(((town, ep), dict(args, fail_dir=os.path.join(out, "failures")), idx))
    roads = {}                          # the cross-sections of the town's roads
    for rd in _SEEN["town"].roads if _SEEN else ():
        rs = rd.spec
        roads[int(rd.id)] = {"kind": rs.kind, "oneway": bool(rs.oneway), "lane_width": rs.lane_width,
                             "shoulder": rs.shoulder, "half_width": rs.half_width, "center": rs.center,
                             "edge": rs.edge, "sidewalk": rs.sidewalk, "length": round(float(rd.length), 1)}
    agent = getattr(evaluate, "_AGENT", None) if args["agent"] == "model" else None
    os.makedirs(os.path.join(out, "lat"), exist_ok=True)
    with open(os.path.join(out, "lat", f"{town}_{ep}.json"), "w") as f:
        json.dump({"keys": KEYS, "rows": list(_ROWS), "roads": roads, "status": m.get("status"),
                   "infractions": m.get("infractions"), "agent": args["agent"],
                   "device": getattr(agent, "device", None), "bf16": getattr(agent, "amp", None)}, f)
    return m


def run(argv):
    ap = argparse.ArgumentParser(prog="lat_offset.py run", allow_abbrev=False,
                                 usage="%(prog)s OUT [--res_edge X] [--device D] <scripts/evaluate.py's arguments>",
                                 description="evaluate.py with the lateral offset logged. OUT (first): the folder "
                                             "for eval.json, steps/, lat/, failures/")
    ap.add_argument("--res_edge", default=None, choices=["none", "lane", "classic"],
                    help="edge paint of the residential roads (default: as the town is, 'lane')")
    ap.add_argument("--device", default=None, help="the model's device, e.g. mps (default: $KEI_DEVICE, else "
                                                   "evaluate.py's own choice: cuda if there is one, else cpu)")
    if not argv or argv[0].startswith("-"):     # OUT first: what follows is split between this tool and evaluate.py
        ap.parse_args(["-h"]) if argv and argv[0] in ("-h", "--help") else ap.error("OUT, the output folder, comes first")
    a, rest = ap.parse_known_args(argv[1:])
    for o in ("--out", "--step_log"):
        if any(x == o or x.startswith(o + "=") for x in rest):
            ap.error(f"{o} is set by this tool (under OUT)")
    out = os.path.abspath(argv[0])
    os.makedirs(out, exist_ok=True)
    os.environ[ENV_OUT] = out           # the workers are spawned: they get the settings from the environment
    os.environ.pop(ENV_EDGE, None)
    if a.res_edge:
        os.environ[ENV_EDGE] = a.res_edge
    if a.device:
        os.environ[ENV_DEVICE] = a.device
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump({"res_edge": a.res_edge, "device": os.environ.get(ENV_DEVICE), "evaluate_args": rest}, f, indent=1)
    import evaluate
    global _ORIG
    _ORIG = evaluate.run_route
    evaluate.run_route = run_route
    sys.argv = ["evaluate.py", *rest, "--out", os.path.join(out, "eval.json"), "--step_log", os.path.join(out, "steps")]
    evaluate.main()


# ---------------------------------------------------------------------------------------------------------- report
def road_type(rs):
    return f"{'one-way' if rs['oneway'] else 'two-way'} {rs['kind']} {2 * rs['half_width']:.1f} m"


def collect(d, end, vmin):
    """{road type: numbers} of one run's folder, and its routes' results."""
    import numpy as np
    from keisim.vehicle import EgoVehicle
    files = sorted(glob.glob(os.path.join(d, "lat", "*.json")))
    if not files:
        sys.exit(f"{d}: no lat/*.json (a folder written by 'lat_offset.py run')")
    lat, by_road, routes, spec, status = defaultdict(list), defaultdict(lambda: defaultdict(list)), defaultdict(set), {}, Counter()
    dist, driver = defaultdict(float), set()
    for p in files:
        j = json.load(open(p))
        status[j["status"]] += 1
        if j.get("agent"):
            driver.add(j["agent"] if j["agent"] != "model" else
                       f"model on {j['device']}" + (" (bf16)" if j.get("bf16") else " (fp32)"))
        rows = j["rows"]
        dt = round(rows[1][0] - rows[0][0], 3) if len(rows) > 1 else 0.1
        for t, s, v, la, lane, kind, road, ls, ln in rows:
            if kind != "road" or v < vmin or ls < end or ls > ln - end:
                continue
            rs = j["roads"][str(road)]
            c = road_type(rs)
            spec[c] = rs
            lat[c].append(la)
            dist[c] += v * dt
            by_road[c][road].append(la)
            routes[c].add(p)
    out = {}
    for c in sorted(lat):
        a, rs = np.array(lat[c]), spec[c]
        rm = np.array([np.mean(v) for v in by_road[c].values() if len(v) >= 20])
        # from the lane's centre to the edge of the road surface on the left, less half the car
        room = rs["half_width"] - (0.0 if rs["oneway"] else rs["lane_width"] / 2) - EgoVehicle.WIDTH / 2
        out[c] = {"center": rs["center"], "edge": rs["edge"], "steps": int(len(a)), "m": round(dist[c], 1),
                  "roads": len(by_road[c]), "routes": len(routes[c]),
                  "mean": round(float(a.mean()), 3), "median": round(float(np.median(a)), 3),
                  "p10": round(float(np.percentile(a, 10)), 3), "p90": round(float(np.percentile(a, 90)), 3),
                  "over_0.5m": round(float(np.mean(np.abs(a) > 0.5)), 4),
                  "road_means": {"roads": int(len(rm)), "mean": round(float(rm.mean()), 3) if len(rm) else None,
                                 "min": round(float(rm.min()), 3) if len(rm) else None,
                                 "max": round(float(rm.max()), 3) if len(rm) else None},
                  "left_side_to_edge": round(room - float(a.mean()), 3)}
    return {"routes": len(files), "status": dict(status), "driver": sorted(driver), "types": out}


def report(argv):
    ap = argparse.ArgumentParser(prog="lat_offset.py report")
    ap.add_argument("dirs", nargs="+", help="folders written by 'lat_offset.py run'")
    ap.add_argument("--end", type=float, default=12.0, help="m from a lane's ends left out (the junctions' turns)")
    ap.add_argument("--vmin", type=float, default=2.0, help="m/s: slower steps are left out (standing, creeping)")
    ap.add_argument("--json", default=None, metavar="FILE", help="save the numbers")
    a = ap.parse_args(argv)
    res = {d: collect(d, a.end, a.vmin) for d in a.dirs}
    for d, r in res.items():
        print(f"\n== {d}: {r['routes']} routes, {r['status']}" + (f", {', '.join(r['driver'])}" if r["driver"] else ""))
        for c, x in r["types"].items():
            rm = x["road_means"]
            print(f"{c} (centre {x['center']}, edge {x['edge']})\n"
                  f"   steps {x['steps']}, about {x['m']:.0f} m, {x['roads']} roads, {x['routes']} routes\n"
                  f"   offset mean {x['mean']:+.2f} m, median {x['median']:+.2f}, 10-90 % {x['p10']:+.2f} .. {x['p90']:+.2f},"
                  f" |offset| > 0.5 m: {100 * x['over_0.5m']:.1f} %")
            if rm["roads"]:
                print(f"   per road (>= 20 steps, {rm['roads']} roads): mean of means {rm['mean']:+.2f},"
                      f" range {rm['min']:+.2f} .. {rm['max']:+.2f}")
            print(f"   car's left side to the road surface's left edge at the mean: {x['left_side_to_edge']:.2f} m")
    types = sorted({c for r in res.values() for c in r["types"]})
    print(f"\nmean offset from the lane centre, + = left (steps >= {a.vmin:g} m/s, >= {a.end:g} m from the lane's ends)\n")
    print("| road | " + " | ".join(a.dirs) + " |\n|---|" + "---|" * len(a.dirs))
    for c in types:
        cells = [f"{x['mean']:+.2f} m ({x['roads']} roads, {x['m']:.0f} m)" if x else "-"
                 for x in (r["types"].get(c) for r in res.values())]
        print(f"| {c} | " + " | ".join(cells) + " |")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"end": a.end, "vmin": a.vmin, "runs": res}, f, indent=1)
        print("saved", a.json)


if __name__ == "__main__":
    cmds = {"run": run, "report": report}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]](sys.argv[2:])
