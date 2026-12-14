"""Round 19's measure: what the light head reads while the car waits at a red or yellow light near its stop line.

Round 18 (docs/roadmap.md 2k) found mc19p's new red-light runs at signalised right turns: the car stands 3-7 m before
the stop line, reads the red as "none" (hidden_right #10) or "green" (long3c #1), the RedHold of the safety layer
does not act (it acts on the model's own red / yellow only) and the model sets off on red. mc18p read red there.

evaluate.py --step_log DIR writes DIR/TOWN_EP.json per route (keys t, s, v, reason, tl_gt, tl_pred, target_model,
target_expert; the route's stop lines). Per DIR, over the steps where the expert's light ahead is red or yellow, the
car stands (v < --stand_v) and the next stop line of the route is at most --near m ahead (or --behind m behind the
car's centre): the share of the model's readings per class, and the "red go" steps among them, where the light is
red, the model does not read red, yellow or red-with-arrow and its own target speed is --go m/s or more. Routes with
a red-go step are listed (TOWN_EP). Several DIRs: one block each, so two models can be put side by side.

tl_gt is the expert's light, not round 15's visible-only label (keipilot.data.visible_tl): a red lamp above the
cameras' view reads "none" to a model trained with --tl_visible. The listed routes are the ones to look at in video.

  python tools/tl_stand_report.py runs/steps/mac/mc19p_hidden_right runs/steps/mac/mc20p_hidden_right
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter

NAMES = ("red", "yellow", "green", "none", "arrow")
STOP_RED = (0, 1, 4)        # model readings that count as "stop" (red, yellow, red with a lit right arrow)


def next_stop(stops, s, behind):
    """The distance from s to the first stop line of the route at most `behind` m behind s (None: none left)."""
    d = [ss - s for ss, _ in stops if ss - s >= -behind]
    return min(d) if d else None


def report(d, near=15.0, behind=2.0, stand_v=0.5, go=1.0):
    """The counts of one step-log directory: (n, Counter of readings, red steps, red-go steps, red-go routes)."""
    c, n, red, go_n, go_routes = Counter(), 0, 0, 0, []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        z = json.load(open(f))
        k = z["keys"]
        si, vi, gi, pi, ti = (k.index(x) for x in ("s", "v", "tl_gt", "tl_pred", "target_model"))
        stops = z.get("stops", [])
        hit = False
        for r in z["rows"]:
            if r[pi] is None or r[gi] not in (0, 1) or r[vi] >= stand_v:
                continue
            ds = next_stop(stops, r[si], behind)
            if ds is None or ds > near:
                continue
            n += 1
            c[r[pi]] += 1
            if r[gi] == 0:
                red += 1
                if r[pi] not in STOP_RED and r[ti] is not None and r[ti] >= go:
                    go_n += 1
                    hit = True
        if hit:
            go_routes.append(os.path.splitext(os.path.basename(f))[0])
    return n, c, red, go_n, go_routes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--near", type=float, default=15.0, help="m: the stop line at most this far ahead")
    ap.add_argument("--behind", type=float, default=2.0, help="m: or this far behind the car's centre")
    ap.add_argument("--stand_v", type=float, default=0.5, help="m/s: standing below this")
    ap.add_argument("--go", type=float, default=1.0, help="m/s: the model's target that counts as setting off")
    args = ap.parse_args()
    for d in args.dirs:
        n, c, red, go_n, routes = report(d, args.near, args.behind, args.stand_v, args.go)
        print(os.path.basename(os.path.normpath(d)))
        if not n:
            print("  no standing steps at a red or yellow light near a stop line")
            continue
        print(f"  standing at red/yellow, stop line within {args.near:g} m: n={n:6}  " +
              "  ".join(f"{NAMES[t]} {100 * c[t] / n:5.1f}%" for t in range(5) if c[t] or t < 4))
        print(f"  red steps {red}, red-go steps {go_n} ({100 * go_n / max(red, 1):.2f}%), routes {len(routes)}"
              + (": " + " ".join(routes) if routes else ""))


if __name__ == "__main__":
    main()
