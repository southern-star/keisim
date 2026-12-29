#!/usr/bin/env python
"""The training town (keisim/training_town.py) for KeiSim Next: web/towns/town_training_v1.json, a keisim-town with the names
of its streets, the way round and the quarters (districts) in which a drive is measured. Houses, trees, signs and people
are not in it: web/next/src/world/training makes them up in the browser from a number.

    python scripts/export_training.py [--out web/towns]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
from export_town import export_town  # noqa: E402
from keisim.training_town import DISTRICTS, LINES, NODES, ROUND, VERSION, training_town  # noqa: E402

OPEN = ("parking", "park", "vacant")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "towns"))
    a = ap.parse_args()
    town = training_town()
    town.extra_lots = True             # lots for the houses behind the first row
    data = export_town(town)
    names = list(LINES)
    data["origin"], data["far_town"] = [0.0, -60.0], False
    data["parcels"] = [p for p in data["parcels"] if p["kind"] not in OPEN or p["row"] == 1]
    data["streets"] = {}
    for i, (street, *_) in enumerate(LINES.values()):
        data["streets"].setdefault(street, []).append(i)
    five = town.junctions[list(NODES).index("X5")]
    data["training"] = {"nodes": {k: i for i, k in enumerate(NODES)}, "round": [names.index(k) for k in ROUND],
                        "districts": {k: [names.index(r) for r in v] for k, v in DISTRICTS.items()},
                        "five": [*(round(float(v), 1) for v in five.pos), five.radius]}
    path = os.path.join(a.out, f"town_training_{VERSION}.json")
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(len(data["roads"]), "roads,", round(sum(r["length"] for r in data["roads"])), "m,", len(data["parcels"]), "lots,",
          len(data["signals"]), "lights,", len(data["stop_signs"]), "止まれ,", os.path.getsize(path), "bytes", data["bbox"])


if __name__ == "__main__":
    main()
