"""Round 20's measure: how late the model stops where the expert stops, and how late it sets off again.

Round 19 (docs/roadmap.md 2l) left two weak spots that both come down to timing against the expert:
  - give-way (Sapporo, KeiSim): after the stop line of a 止まれ, at the give-way point before the priority road,
    mc20p either drives on where the expert's target drops 2.8 -> 1.2 -> 0 m/s (811, 1014, 1010), or stops and then
    keeps its target at 0.25-0.65 m/s for about a second after the expert's has gone up to 5.5 m/s (1110, 219);
  - crosswalks past a turn (KeiView): the expert drops its target to 0 within 1.5-2 s of seeing people on the zebra,
    mc20p keeps 5-7 m/s or slows and goes up again.

evaluate.py --step_log DIR writes DIR/TOWN_EP.json per route (keys t, s, v, reason, tl_gt, tl_pred, target_model,
target_expert; target_model is the one after the safety layer). Per DIR and per group of expert reasons
(--group give: yield crossing stop_sign junction_blocked; cw: crosswalk pedestrian):
  - stop: an event starts where the expert's target falls to --stop_v or less with a reason of the group while the
    car moves (v > --move_v). Its delay is the time until the model's target is at most --stop_v too (or the car
    stands); events where that takes more than --late s are counted as late, and their routes listed.
  - run-on: of the steps where the expert's target is at most --stop_v with a reason of the group and the car moves,
    the share where the model's target is above --fast m/s (round 19's 29 % / 53 % in KeiView's hidden_right).
  - start: an event starts where the car stands (v < --stand_v), the expert's target was at most --stop_v with a
    reason of the group and goes up to --go m/s or more. Its delay is the time until the model's target is --go m/s
    or more (events that end with the route are left out); the ones over --late s are counted and their routes listed.
  - give-way stops (--group give): the count the roadmap follows from round to round (2m, 2q). An event starts where the
    expert's target falls to 0.3 m/s or less with the reason yield while the car moves (over 1 m/s); it is made when
    the car itself is below 0.3 m/s within 3 s. About half the events are over within a second, so the ones the expert
    holds for 1 s or more are counted apart. A new event starts 3 s after the last one at the earliest.
Several DIRs: one block each, so two models can be put side by side.

  python tools/hold_delay_report.py --group give runs/steps/mac/mc20p_sapporo runs/steps/mac/mc21p_sapporo
"""
from __future__ import annotations

import argparse
import glob
import json
import os

GROUPS = {"give": ("yield", "crossing", "stop_sign", "junction_blocked"), "cw": ("crosswalk", "pedestrian")}


def events(rows, idx, reasons, stop_v=0.5, move_v=1.0, stand_v=0.5, go=2.0, fast=3.0):
    """One route's rows: (stop delays, stop events that never caught up, run-on steps, run-on of them fast,
    start delays). A delay is None where the route ended first."""
    ti, vi, ri, mi, ei = idx
    stops, runs, fast_n, starts = [], 0, 0, []
    n = len(rows)
    for i, r in enumerate(rows):
        m, e, v = r[mi], r[ei], r[vi]
        if m is None:
            continue
        held = e <= stop_v and r[ri] in reasons
        if held and v > move_v:
            runs += 1
            fast_n += int(m > fast)
        prev = rows[i - 1] if i else None
        if prev is None:
            continue
        if held and prev[ei] > stop_v and v > move_v:           # the expert starts to hold while the car moves
            d = None
            for q in rows[i:]:
                if q[mi] is not None and (q[mi] <= stop_v or q[vi] < stand_v):
                    d = round(q[ti] - r[ti], 1)
                    break
            stops.append(d)
        if (e >= go and prev[ei] <= stop_v and prev[ri] in reasons and v < stand_v):   # the expert sets off
            d = None
            for q in rows[i:]:
                if q[mi] is not None and q[mi] >= go:
                    d = round(q[ti] - r[ti], 1)
                    break
            starts.append(d)
    return stops, runs, fast_n, starts


def give_stops(rows, idx, within=3.0, held_v=0.3):
    """One route's give-way stops: [(seconds the expert holds, up to `within`; the car stood within `within` s)]."""
    ti, vi, ri, _, ei = idx
    out, i = [], 1
    while i < len(rows):
        a, b = rows[i - 1], rows[i]
        if b[ri] == "yield" and b[ei] <= held_v < a[ei] and b[vi] > 1.0:
            w = [q for q in rows[i:] if q[ti] <= b[ti] + within]
            held = next((k for k, q in enumerate(w) if q[ei] > held_v), len(w))
            out.append((held * (rows[1][ti] - rows[0][ti]), min(q[vi] for q in w) < 0.3))
            i += len(w)
        i += 1
    return out


def quant(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def report(d, reasons, late=1.0, **kw):
    """The counts of one step-log directory, a dict."""
    out = {"routes": 0, "stop": [], "stop_missed": 0, "runs": 0, "fast": 0, "start": [], "late_stop": [],
           "late_start": [], "give": []}
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        z = json.load(open(f))
        k = z["keys"]
        idx = tuple(k.index(x) for x in ("t", "v", "reason", "target_model", "target_expert"))
        st, runs, fast_n, sta = events(z["rows"], idx, reasons, **kw)
        out["give"] += give_stops(z["rows"], idx)
        name = os.path.splitext(os.path.basename(f))[0]
        out["routes"] += 1
        out["runs"] += runs
        out["fast"] += fast_n
        for x in st:
            if x is None:
                out["stop_missed"] += 1
            else:
                out["stop"].append(x)
            if x is None or x > late:
                out["late_stop"].append(name)
        for x in sta:
            if x is None:
                continue
            out["start"].append(x)
            if x > late:
                out["late_start"].append(name)
    return out


def fmt(xs):
    if not xs:
        return "n=0"
    return f"n={len(xs):5}  median {quant(xs, 0.5):4.1f} s  p90 {quant(xs, 0.9):4.1f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--group", default="give", choices=list(GROUPS))
    ap.add_argument("--stop_v", type=float, default=0.5, help="m/s: a target at most this counts as holding")
    ap.add_argument("--move_v", type=float, default=1.0, help="m/s: the car moves above this")
    ap.add_argument("--stand_v", type=float, default=0.5, help="m/s: the car stands below this")
    ap.add_argument("--go", type=float, default=2.0, help="m/s: a target that counts as setting off")
    ap.add_argument("--fast", type=float, default=3.0, help="m/s: the model's target that counts as running on")
    ap.add_argument("--late", type=float, default=1.0, help="s: a delay above this is late")
    args = ap.parse_args()
    reasons = GROUPS[args.group]
    kw = dict(stop_v=args.stop_v, move_v=args.move_v, stand_v=args.stand_v, go=args.go, fast=args.fast)
    for d in args.dirs:
        o = report(d, reasons, args.late, **kw)
        print(f"{os.path.basename(os.path.normpath(d))}  ({args.group}: {' '.join(reasons)}; {o['routes']} routes)")
        if not o["routes"]:
            print("  no step logs")
            continue
        print(f"  stop delay   {fmt(o['stop'])}  never caught up {o['stop_missed']}  "
              f"late (> {args.late:g} s) {len(o['late_stop'])}")
        print(f"  run-on       {o['fast']} of {o['runs']} held steps with the car moving "
              f"({100 * o['fast'] / max(o['runs'], 1):.1f}%) had the model's target above {args.fast:g} m/s")
        print(f"  start delay  {fmt(o['start'])}  late (> {args.late:g} s) {len(o['late_start'])}")
        if args.group == "give":
            long = [m for h, m in o["give"] if h >= 1.0 - 1e-6]
            print(f"  give-way stops  made within 3 s {sum(m for _, m in o['give'])} / {len(o['give'])}; "
                  f"of those held for 1 s or more {sum(long)} / {len(long)}")
        for key, label in (("late_stop", "late stops"), ("late_start", "late starts")):
            if o[key]:
                names = sorted(set(o[key]))
                print(f"    {label}: {' '.join(names[:30])}{' ...' if len(names) > 30 else ''}")


if __name__ == "__main__":
    main()
