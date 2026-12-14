#!/usr/bin/env python3
"""How much lane information the OpenStreetMap extracts of the real towns carry (data/osm/<name>.json).

    uv run scripts/osm_lane_tags.py                      # every box of keisim.realworld.OSM_BOXES
    uv run scripts/osm_lane_tags.py --names osm_nishioi

Per box and per class of road (arterial: motorway .. secondary and their links; tertiary; local: unclassified,
residential, living_street; service), by road length inside the box: the share that has `lanes`, `maxspeed`,
`oneway`, `lane_markings`, `width`; the length with 2+ lanes in one direction; the length with any
`turn:lanes*` (which lane goes where). Then the junction approaches (a node inside the box where 3+ arms of
non-service roads meet; signalised if a traffic_signals node lies within 20 m): how many know their lane count and
how many have turn:lanes.

No way in any of the five extracts (fetched October 2026) has turn:lanes; data/police/README.md has the rest of
that check.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from keisim.realworld import OSM_BOXES  # noqa: E402

GROUP = {"motorway": "arterial", "trunk": "arterial", "primary": "arterial", "secondary": "arterial",
         "motorway_link": "arterial", "trunk_link": "arterial", "primary_link": "arterial",
         "secondary_link": "arterial", "tertiary": "tertiary", "tertiary_link": "tertiary",
         "unclassified": "local", "residential": "local", "living_street": "local", "service": "service"}
ORDER = ["arterial", "tertiary", "local", "service"]
TURN_KEYS = ("turn:lanes", "turn:lanes:forward", "turn:lanes:backward")


def dist(a, b):
    lat = math.radians((a[0] + b[0]) / 2)
    dy = (b[0] - a[0]) * 111320.0
    dx = (b[1] - a[1]) * 111320.0 * math.cos(lat)
    return math.hypot(dx, dy)


def inside(p, box):
    return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]


def num(v):
    try:
        return float(str(v).split(";")[0])
    except ValueError:
        return None


def oneway(tags):
    v = tags.get("oneway")
    return 1 if v in ("yes", "1", "true") else -1 if v == "-1" else 0


def lanes_dir(tags, d):
    """Lanes carrying traffic in direction d (+1 along the nodes, -1 against), or None if untagged."""
    ow = oneway(tags)
    if ow:
        return num(tags.get("lanes")) if ow == d else 0.0
    v = num(tags.get("lanes:forward" if d > 0 else "lanes:backward"))
    if v is not None:
        return v
    n = num(tags.get("lanes"))
    return None if n is None else n / 2.0


def turn_dir(tags, d):
    ow = oneway(tags)
    if ow:
        return tags.get("turn:lanes") if ow == d else None
    return tags.get("turn:lanes:forward" if d > 0 else "turn:lanes:backward")


def report(name, path):
    box = OSM_BOXES[name]
    osm = json.load(open(path, encoding="utf-8"))
    nodes = {e["id"]: (e["lat"], e["lon"]) for e in osm["elements"] if e["type"] == "node"}
    signals = [nodes[e["id"]] for e in osm["elements"]
               if e["type"] == "node" and e.get("tags", {}).get("highway") == "traffic_signals"]
    ways = [e for e in osm["elements"] if e["type"] == "way" and e.get("tags", {}).get("highway") in GROUP
            and e["tags"].get("area") != "yes"]
    km = defaultdict(Counter)               # group -> what -> metres inside the box
    lanes_hist = defaultdict(Counter)
    turn_values, turn_roads = Counter(), Counter()
    for w in ways:
        t, g = w["tags"], GROUP[w["tags"]["highway"]]
        pts = [nodes[i] for i in w["nodes"] if i in nodes]
        m = sum(dist(a, b) for a, b in zip(pts, pts[1:]) if inside(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), box))
        if m <= 0:
            continue
        w["_m"] = m
        c = km[g]
        c["all"] += m
        if "lanes" in t:
            c["lanes"] += m
            lanes_hist[g][("oneway " if oneway(t) else "") + str(t["lanes"])] += m
        if any(k in t for k in TURN_KEYS):
            c["turn"] += m
            turn_roads[(t.get("name", "(no name)"), t["highway"])] += m
            for k in TURN_KEYS:
                if k in t:
                    turn_values[t[k]] += 1
        for k in ("maxspeed", "lane_markings", "width", "lanes:forward", "lanes:backward", "oneway"):
            if k in t:
                c[k] += m
        multi = max((lanes_dir(t, d) or 0.0) for d in (1, -1)) >= 1.5
        if multi:
            c["multi"] += m
            if any(k in t for k in TURN_KEYS):
                c["multi_turn"] += m
    print(f"\n===== {name}   box {box}")
    print(f"{'group':10s} {'km':>6s} {'lanes':>7s} {'maxspd':>7s} {'oneway':>7s} {'mark':>6s} {'width':>6s}"
          f" {'2+/dir km':>10s} {'turn:lanes km':>14s} {'of 2+/dir':>10s}")
    for g in ORDER:
        c = km[g]
        if not c["all"]:
            continue
        pc = lambda k: f"{100 * c[k] / c['all']:5.0f} %"
        of_multi = f"{100 * c['multi_turn'] / c['multi']:5.0f} %" if c["multi"] else "    -"
        print(f"{g:10s} {c['all'] / 1000:6.2f} {pc('lanes')} {pc('maxspeed')} {pc('oneway')} {pc('lane_markings'):>6s}"
              f" {pc('width'):>6s} {c['multi'] / 1000:10.2f} {c['turn'] / 1000:14.2f} {of_multi:>10s}")
    for g in ORDER:
        if lanes_hist[g]:
            print(f"  lanes= on {g}: " + ", ".join(f"{k}: {v / 1000:.2f} km" for k, v in lanes_hist[g].most_common(8)))
    print("  turn:lanes values:", dict(turn_values.most_common(12)) or "none")
    print("  roads with turn:lanes:", [(n, h, round(m)) for (n, h), m in turn_roads.most_common(8)] or "none")

    # junction approaches (service roads left out): a node inside the box where 3+ road arms meet
    arms = defaultdict(list)                # node -> [(way, direction of travel that arrives at the node)]
    for w in ways:
        if GROUP[w["tags"]["highway"]] == "service" or "_m" not in w:
            continue
        ns = w["nodes"]
        for i, n in enumerate(ns):
            if i > 0:
                arms[n].append((w, 1))      # arriving along the way's direction
            if i < len(ns) - 1:
                arms[n].append((w, -1))     # arriving against it
    stat = defaultdict(Counter)
    for n, a in arms.items():
        if len(a) < 3 or n not in nodes or not inside(nodes[n], box):
            continue
        sig = any(dist(nodes[n], s) <= 20.0 for s in signals)
        for w, d in a:
            t = w["tags"]
            ld = lanes_dir(t, d)
            if ld == 0.0:                   # one-way leading away: not an approach
                continue
            g = GROUP[t["highway"]]
            for key in ((g, "all"), (g, "signal")) if sig else ((g, "all"),):
                c = stat[key]
                c["n"] += 1
                c["lanes"] += ld is not None
                c["turn"] += turn_dir(t, d) is not None
                if ld is not None and ld >= 1.5:
                    c["multi"] += 1
                    c["multi_turn"] += turn_dir(t, d) is not None
    print("  junction approaches (3+ arms, no service roads):")
    for g in ORDER[:3]:
        for kind in ("all", "signal"):
            c = stat[(g, kind)]
            if c["n"]:
                print(f"    {g:9s} {kind:6s}: {c['n']:4d} approaches, lanes known {c['lanes']:4d}, turn:lanes {c['turn']:3d};"
                      f" 2+ lanes/dir {c['multi']:3d}, of which turn:lanes {c['multi_turn']:3d}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--names", nargs="+", default=sorted(OSM_BOXES), choices=sorted(OSM_BOXES))
    ap.add_argument("--dir", default=os.path.join(ROOT, "data", "osm"), help="where the <name>.json extracts are")
    a = ap.parse_args()
    for name in a.names:
        report(name, os.path.join(a.dir, f"{name}.json"))


if __name__ == "__main__":
    main()
