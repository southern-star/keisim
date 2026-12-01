"""Round 15's diagnostic C2: what the light head reads where the signal heads are not drawn.

evaluate.py --signal_heads none --step_log DIR runs a model with every signal head left out of KeiSim's frames (the
lights still control everyone). Per step log (DIR/TOWN_EP.json): the share of the model's light readings per class,
for the steps where the expert has a light ahead (tl_gt 0-2: a light the cameras cannot show, so the visible-only
answer is "none"), split by moving / standing, and for the steps without one. Several DIRs: one row each.

  python tools/nosig_report.py runs/steps/mc15_long3c_none runs/steps/mc16_long3c_none
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter

NAMES = ("red", "yellow", "green", "none", "arrow")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    args = ap.parse_args()
    for d in args.dirs:
        c = Counter()
        for f in glob.glob(os.path.join(d, "*.json")):
            z = json.load(open(f))
            k = z["keys"]
            gi, pi, vi = k.index("tl_gt"), k.index("tl_pred"), k.index("v")
            for r in z["rows"]:
                if r[pi] is None:
                    continue
                where = "light" if r[gi] < 3 else "no_light"
                c[(where, "all", r[pi])] += 1
                if where == "light":
                    c[(where, "moving" if r[vi] > 2.0 else "standing", r[pi])] += 1
        print(os.path.basename(os.path.normpath(d)))
        for where, part in (("light", "all"), ("light", "moving"), ("light", "standing"), ("no_light", "all")):
            n = sum(v for (w, p, _), v in c.items() if w == where and p == part)
            if n:
                print(f"  {where:8} {part:8} n={n:6} " +
                      "  ".join(f"{NAMES[t]} {100 * c[(where, part, t)] / n:5.1f}%" for t in range(5)
                                if c[(where, part, t)] or t < 4))


if __name__ == "__main__":
    main()
