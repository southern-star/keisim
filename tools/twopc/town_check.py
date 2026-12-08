#!/usr/bin/env python3
"""How many one-way roads the KeiSim town of an OSM box has, and how many of them KeiSim draws without edge lines:
the check of round 16p's training box before collecting (Mc v0.13.0 drifts left on one-way roads).

Builds the town as collect.py --osm_towns does (cache data/osm/<name>.json; fetched from Overpass the first time)
and prints keisim/realworld.py's graph_report plus the one-way roads by edge paint. Exit 1 when the one-way roads
without edge lines add up to less than --min_km (default 0: report only). --res_edge none: the residential roads without edge lines, as
collect.py and tools/lat_offset.py draw them with --res_edge none. (12-08: Nishi-Oi has 25 one-way roads, 1.41 km,
all with edge lines as the town is; with --res_edge none 18 of them lose them.)

  uv run python tools/twopc/town_check.py osm_tky_w:35.612,139.704,35.623,139.717 osm_nishioi --min_km 0.7
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from keisim.realworld import OSM_BOXES, graph_report, osm_town  # noqa: E402


def spec(s):
    """NAME (a box of OSM_BOXES) or NAME:S,W,N,E, as collect.py --osm_towns."""
    name, _, box = s.partition(":")
    return name, (tuple(float(x) for x in box.split(",")) if box else OSM_BOXES[name])


def oneway_km(town):
    """(km of one-way roads, km of those without edge lines, count of each)."""
    one = [r for r in town.roads if r.spec.oneway]
    bare = [r for r in one if r.spec.edge in (None, "none")]
    return sum(r.length for r in one) / 1000, sum(r.length for r in bare) / 1000, len(one), len(bare)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("towns", nargs="+", metavar="NAME[:S,W,N,E]")
    ap.add_argument("--seed", type=int, default=1000, help="the town variant's seed (collect.py's --osm_seed0)")
    ap.add_argument("--res_edge", default=None, choices=["none", "lane", "classic"],
                    help="edge paint of the residential roads, as collect.py's and tools/lat_offset.py's --res_edge")
    ap.add_argument("--min_km", type=float, default=0.0,
                    help="exit 1 if a town's one-way roads without edge lines are shorter than this (km)")
    args = ap.parse_args()
    if args.res_edge:
        from keisim.config import ROAD_KINDS
        ROAD_KINDS["residential"]["edge"] = args.res_edge
    short = []
    for s in args.towns:
        name, box = spec(s)
        town = osm_town(box, cache=f"data/osm/{name}.json", name=f"{name}_s{args.seed}", seed=args.seed)
        km, bare_km, n, n_bare = oneway_km(town)
        print(f"== {name} {box}")
        print(graph_report(town))
        print(f"one-way: {n} roads {km:.2f} km, without edge lines: {n_bare} roads {bare_km:.2f} km")
        if bare_km < args.min_km:
            short.append(name)
    if short:
        print(f"too few one-way roads without edge lines (< {args.min_km} km): {' '.join(short)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
