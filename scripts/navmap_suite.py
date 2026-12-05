"""The map-error suite (navigation P2, docs/navigation.md): the routes to a destination of the nav suite, driven with
the command and target point from a road-level map, clean and with errors put in, and a table of the results.

  python scripts/navmap_suite.py --agent model --ckpt runs/keipilot.pt               # every condition, then the table
  python scripts/navmap_suite.py --agent expert --rig front --conditions route map drop10
  python scripts/navmap_suite.py --agent model --ckpt runs/keipilot.pt --osm_town osm_nishioi   # a real town
  python scripts/navmap_suite.py --report runs/eval/navmap/keipilot_nav                # the table only
  python scripts/navmap_suite.py --agent model --ckpt runs/keipilot_nav1/last.pt --stop_at_goal   # stop there (P3)
  python scripts/navmap_suite.py --agent model --ckpt runs/keipilot.pt --guide fused   # the map fitted onto the ground
  python scripts/navmap_suite.py --agent model --ckpt runs/keipilot.pt --guide fused \
      --memory_dir runs/eval/navmap/walk_nav_memory/memory                          # ... with what other cars learnt

Each condition is one scripts/evaluate.py run (its other arguments, --workers, --ckpt, --rig, ..., are passed on), into
runs/eval/navmap/<tag>_<suite or town>/<condition>.json; a run whose file is there already is not run again (--force).
The table (table.md in that folder) has, for each condition: the routes that arrived, DS and RC, the routes the map
had no route for, the routes the world could not follow the map on (replanned), how much longer the routes were than
on the town's own lanes, and how far the map's guidance was from the world route's (target point m, the angle to it
from the car, the share of the time the command differed). --stop_at_goal (navigation P3): the cars stop at the
destination (evaluate.py --stop_at_goal 1), into <tag>_<suite or town>_stop; the table then also has how far from it
they stood (mean of |m|) and the routes that drove on past it (overshoot). --guide fused (navigation P4a,
docs/learned_map.md): the map's conditions with the map fitted onto the ground the car sees (evaluate.py --guide fused),
into <tag>_<suite or town>_fused (and _stop); the condition route is the world route's guidance as always.
--memory_dir (navigation P4b): each map condition planned on the map with what was remembered of it put in
(evaluate.py --map_memory <dir>/<condition>_{town}.json: scripts/guide_walk.py --memory writes them), into ..._memory.
--local_map truth | model (navigation P4c, with --guide fused): the ground the car sees from the rig's cameras' true
labels and depth, or from a model's seg and depth (--ground_ckpt, e.g. mc14d), into ..._lmtruth / ..._lmmodel; with
--wide_see M, the wide camera's only up to M m (evaluate.py --wide_see), into ..._lmmodel_wide<M>.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

MAP = ["--nav_map", "road", "--guide", "map"]
CONDITIONS = {
    "route": [],                                     # the world route's guidance: the nav suite as it always was
    "map": MAP,                                      # the town's own roads as a map, without errors
    "shift2": MAP + ["--map_error", "shift=2"],      # its geometry off by 2 m RMS (smooth, ~300 m across)
    "shift5": MAP + ["--map_error", "shift=5"],
    "shift10": MAP + ["--map_error", "shift=10"],
    "drop5": MAP + ["--map_error", "drop=0.05"],     # 5 % of its roads missing
    "drop10": MAP + ["--map_error", "drop=0.1"],
    "drop20": MAP + ["--map_error", "drop=0.2"],
    "oneway10": MAP + ["--map_error", "oneway=0.1"],     # 10 % of its roads with the wrong one-way
    "oneway20": MAP + ["--map_error", "oneway=0.2"],
    "all": MAP + ["--map_error", "shift=5,drop=0.1,oneway=0.1"],
    "osm": ["--nav_map", "osm", "--guide", "map"],   # --osm_town only: the town's OpenStreetMap data as it is
}
DEFAULT = [c for c in CONDITIONS if c != "osm"]


def summary(path):
    with open(path) as f:
        return json.load(f)["summary"]


def row(name, s, stop=False):
    nav, g = s.get("nav", {}), s.get("guide")
    n = s["routes"]
    cell = lambda v, f="{:.2f}": "–" if v is None else f.format(v)          # noqa: E731
    out = [name, f"{nav.get('arrived', '–')}/{n}", cell(s["DS"]), cell(s["RC"]), str(nav.get("no_route", 0)),
           str(nav.get("routes_with_map_events", "–")), cell(nav.get("length_ratio_mean")),
           cell(g and g["tp_err_mean"], "{:.1f}"), cell(g and g["tp_err_p95"], "{:.1f}"),
           cell(g and g["angle_p95"], "{:.1f}"), cell(g and 100 * g["cmd_wrong"], "{:.1f}")]
    if stop:
        out += [cell(nav.get("stop_err_mean")), str(nav.get("overshoot", "–"))]
    return out


def report(folder, names=None):
    names = names or [c for c in CONDITIONS if os.path.exists(os.path.join(folder, f"{c}.json"))]
    sums = {c: summary(os.path.join(folder, f"{c}.json")) for c in names if os.path.exists(os.path.join(folder, f"{c}.json"))}
    stop = any("stop_err_mean" in s.get("nav", {}) for s in sums.values())
    head = ["condition", "arrived", "DS", "RC", "no route", "replanned", "length ×", "tp err m", "tp err p95",
            "angle p95 °", "cmd wrong %"] + (["stop err m", "overshoot"] if stop else [])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c, s in sums.items():
        lines.append("| " + " | ".join(row(c, s, stop)) + " |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(folder, "table.md"), "w") as f:
        f.write(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", nargs="+", default=None, choices=list(CONDITIONS),
                    help=f"default: {' '.join(DEFAULT)} (and osm with --osm_town)")
    ap.add_argument("--agent", default="expert", choices=["expert", "model"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--osm_town", default=None, help="a real town (keisim.realworld.OSM_BOXES) instead of the nav "
                                                     "suite: --routes routes of --route_length m (default 20, 800)")
    ap.add_argument("--routes", type=int, default=20)
    ap.add_argument("--route_length", type=float, default=800.0)
    ap.add_argument("--tag", default=None, help="the runs' folder name (default: the agent's or checkpoint's)")
    ap.add_argument("--force", action="store_true", help="run the conditions whose results are there again")
    ap.add_argument("--stop_at_goal", action="store_true", help="the cars stop at the destination (navigation P3)")
    ap.add_argument("--guide", default="map", choices=["map", "fused"],
                    help="the map's guidance as it is (P2), or fitted onto the ground the car sees (P4a)")
    ap.add_argument("--memory_dir", default=None, help="the MapMemory files <condition>_<town>.json (P4b)")
    ap.add_argument("--local_map", default="oracle", choices=["oracle", "truth", "model"],
                    help="--guide fused: what the car sees of the ground (evaluate.py --local_map, P4c)")
    ap.add_argument("--ground_ckpt", default="", help="--local_map model: the checkpoint with the depth head")
    ap.add_argument("--wide_see", type=float, default=None, metavar="M",
                    help="--local_map truth | model: the wide camera's labels only up to M m (evaluate.py --wide_see)")
    ap.add_argument("--report", default=None, help="only write the table of the results in this folder")
    args, rest = ap.parse_known_args()
    if args.report:
        print(report(args.report), end="")
        return
    if args.agent == "model" and not args.ckpt:
        ap.error("--agent model needs --ckpt")
    if args.local_map != "oracle" and args.guide != "fused":
        ap.error("--local_map is for --guide fused")
    if args.wide_see is not None and args.local_map == "oracle":
        ap.error("--wide_see is for --local_map truth or model")
    conds = args.conditions or (DEFAULT + (["osm"] if args.osm_town else []))
    if "osm" in conds and not args.osm_town:
        ap.error("condition osm is for --osm_town")
    tag = args.tag or ("expert" if args.agent == "expert" else
                       os.path.basename(os.path.dirname(args.ckpt)) if os.path.basename(args.ckpt) in ("last.pt", "best.pt")
                       else os.path.splitext(os.path.basename(args.ckpt))[0])
    where = args.osm_town or "nav"
    folder = os.path.join("runs", "eval", "navmap", f"{tag}_{where}" + ("_fused" if args.guide == "fused" else "")
                          + ("_memory" if args.memory_dir else "")
                          + ("" if args.local_map == "oracle" else f"_lm{args.local_map}")
                          + ("" if args.wide_see is None else f"_wide{args.wide_see:g}")
                          + ("_stop" if args.stop_at_goal else ""))
    os.makedirs(folder, exist_ok=True)
    base = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate.py"),
            "--agent", args.agent, *(["--ckpt", args.ckpt] if args.ckpt else [])]
    base += (["--osm_town", args.osm_town, "--via_nav", "1", "--routes", str(args.routes),
              "--route_length", f"{args.route_length:g}"] if args.osm_town else ["--suite", "nav"])
    base += ["--stop_at_goal", "1"] if args.stop_at_goal else []
    for c in conds:
        out = os.path.join(folder, f"{c}.json")
        if os.path.exists(out) and not args.force:
            print(f"{c}: {out} is there", flush=True)
            continue
        cond = [("fused" if a == "map" and k and CONDITIONS[c][k - 1] == "--guide" else a)
                for k, a in enumerate(CONDITIONS[c])] if args.guide == "fused" else CONDITIONS[c]
        if args.memory_dir and c != "route":
            cond = cond + ["--map_memory", os.path.join(args.memory_dir, f"{c}_{{town}}.json")]
        if args.local_map != "oracle" and "fused" in cond:
            cond = cond + ["--local_map", args.local_map]
            cond += ["--ground_ckpt", args.ground_ckpt] if args.ground_ckpt else []
            cond += ["--wide_see", f"{args.wide_see:g}"] if args.wide_see is not None else []
        cmd = base + cond + rest + ["--out", out]
        print(f"{c}:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    print(report(folder, conds), end="")
    print("saved", os.path.join(folder, "table.md"))


if __name__ == "__main__":
    main()
