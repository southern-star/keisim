"""docs/longitudinal.md L4: the give-way stops of --long_log runs, and what other ways to read the speed head would
have asked for at them.

evaluate.py --speed_decode reads the model's target at a quantile of the speed head's distribution instead of its
mean (keipilot/safety.py). Two runs with different decodes do not meet the same situations - the traffic goes on
differently from the first different step - so their counts differ by more than the decode. This tool puts the
decode alone side by side. Per run (one folder, or several joined with commas: episode sets of one setting):
  - as driven: the stops the expert makes to give way, by tools/hold_delay_report.py's rule on the long log (an event
    starts where the expert's target falls to 0.5 m/s or less with a give-way reason while the car moves; its delay
    is the time until the model's target after the safety layers is 0.5 m/s or less too, or the car stands). Events
    are split by how long the expert holds: under --real s (a flicker: its target is back up before a car could
    stop) or longer.
  - open loop: on the same rows, the target each decode would have had (the head's recorded distribution read again;
    where a safety layer held the target down, the lower of the two). The car moves as recorded, so this says when a
    decode would have asked for the stop, not how the route would have gone on.
  - what the head said: of the events that were late as driven, how many had a stop probability p[0] of --p0 or more
    at any step of the first --late s (only there can a quantile of that size stop earlier than the mean).
  - the cost: how often the model's own target falls by 2 m/s or more in one step, the steps braking at 6 m/s^2 or
    more, and on a free road (the expert cruises at 5 m/s or more) the model's own target and the car's speed
    against the expert's target.
--events lists the stops instead, one row each (the delay as driven, p[0] at the start and at most in the first
--late s, and the delay the mean and q30 would have had on the same rows).

  python tools/decode_replay.py runs/long/l1/s2_mc runs/long/l4/s2_mc_q30 --labels mean q30 --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import long_report as LR  # noqa: E402
from hold_delay_report import GROUPS  # noqa: E402

from keipilot.safety import speed_decode_q  # noqa: E402

DECODES = ("mean", "q40", "q30", "q20")


def load(dirs):
    """The routes of one run: dirs is a folder of --long_log files, or several joined with commas."""
    return [r for d in dirs.split(",") for r in LR.load_dir(d)]


def used(runs):
    """The decode the runs drove with (evaluate.py --speed_decode; "mixed": not one)."""
    names = {r["args"].get("speed_decode") or "mean" for r in runs}
    return names.pop() if len(names) == 1 else "mixed"


def target(r, how):
    """The target after the safety layers that the decode `how` would have had on the route's recorded rows. The
    route's own decode: the recorded one."""
    if how == (r["args"].get("speed_decode") or "mean"):
        return r["tm"]
    P, q = r["probs"], speed_decode_q(how)
    raw = (P * np.arange(P.shape[1])).sum(1) / P.sum(1) if q is None else LR.quantile_decode(P, q)
    raw = np.where(P[:, 0] > 0.5, 0.0, raw)
    held = r["tm"] < r["tr"] - 1e-6                    # a layer asked for less than the model did
    return np.where(held, np.minimum(r["tm"], raw), raw)


def stop_events(r, tm, reasons=GROUPS["give"], stop_v=0.5, move_v=1.0, stand_v=0.5):
    """hold_delay_report.events' stop events of one route with the targets tm: [(row, delay s or None: never before
    the route ended, how long the expert holds s)]."""
    te, v, t = r["te"], r["v"], r["t"]
    hold = (te <= stop_v) & np.isin(r["reason"], reasons)
    out = []
    for i in range(1, r["n"]):
        if not (hold[i] and te[i - 1] > stop_v and v[i] > move_v and np.isfinite(tm[i])):
            continue
        done = np.flatnonzero((tm[i:] <= stop_v) | (v[i:] < stand_v))
        e = i
        while e < r["n"] and te[e] <= stop_v:
            e += 1
        out.append((i, round(float(t[i + done[0]] - t[i]), 1) if len(done) else None, round((e - i) * LR.DT, 1)))
    return out


def summary(runs, decodes=DECODES, late=3.0, real=1.0, p0=0.2):
    """The counts of one run (the module's text)."""
    runs = [r for r in runs if r["probs"] is not None]
    in_time = lambda ev: sum(1 for _, d, _ in ev if d is not None and d <= late)
    out = {"decode": used(runs), "routes": len(runs), "events": 0, "real": 0, "in_time": 0, "in_time_real": 0, "never": 0,
           "late_p0": 0, "late_p0_real": 0, "open": {k: {"in_time": 0, "in_time_real": 0} for k in decodes}}
    falls = hard = 0
    for r in runs:
        ev = stop_events(r, r["tm"])
        is_real = [h >= real for _, _, h in ev]
        out["events"] += len(ev)
        out["real"] += sum(is_real)
        out["in_time"] += in_time(ev)
        out["in_time_real"] += in_time([e for e, x in zip(ev, is_real) if x])
        out["never"] += sum(1 for _, d, _ in ev if d is None)
        for (i, d, _), x in zip(ev, is_real):
            if (d is None or d > late) and r["probs"][i:i + int(round(late / LR.DT)) + 1, 0].max() >= p0:
                out["late_p0"] += 1
                out["late_p0_real"] += int(x)
        for k in decodes:
            ev_k = stop_events(r, target(r, k))        # the same rows, so the same events
            out["open"][k]["in_time"] += in_time(ev_k)
            out["open"][k]["in_time_real"] += in_time([e for e in ev_k if e[2] >= real])
        falls += int((np.diff(r["tr"]) <= -2.0).sum())
        hard += int((-r["a"] >= 6.0).sum())
    cat = lambda k: np.concatenate([r[k] for r in runs])
    te, tr, v = cat("te"), cat("tr"), cat("v")
    free = (cat("reason") == "cruise") & (te >= 5.0)
    km = sum(float(r["result"].get("distance", 0.0)) for r in runs) / 1000
    out.update(km=km, falls=falls, falls_per_km=falls / max(km, 1e-9), hard_steps=hard, free_steps=int(free.sum()),
               free_raw_ratio=float(np.mean(tr[free] / te[free])) if free.any() else None,
               free_v_ratio=float(np.mean(v[free] / te[free])) if free.any() else None)
    return out


def markdown(labels, res, late=3.0, real=1.0, p0=0.2):
    f = lambda x, nd=2: "—" if x is None else f"{x:.{nd}f}"
    share = lambda a, b: f"{a} / {b}" + (f"（{100 * a / b:.0f} %）" if b else "")
    decodes = list(res[labels[0]]["open"])
    L = [LR._table(["走行", "読み方", "ルート", f"譲る場面の停止（{late:g} 秒以内 / 全部）", "止まらないまま", f"手本が {real:g} 秒以上止まった場面",
                    f"手本が {real:g} 秒未満で進んだ場面", f"遅れた場面のうち p[0] が {p0:g} 以上になったもの"],
                   [[l, r["decode"], str(r["routes"]), share(r["in_time"], r["events"]), str(r["never"]),
                     share(r["in_time_real"], r["real"]),
                     share(r["in_time"] - r["in_time_real"], r["events"] - r["real"]),
                     f"{r['late_p0']} / {r['events'] - r['in_time']}"] for l, r in res.items()]),
         "",
         LR._table(["走行", "場面"] + [f"{k} で読むと" for k in decodes] + [f"うち手本が {real:g} 秒以上: " + " / ".join(decodes)],
                   [[l, str(r["events"])] + [str(r["open"][k]["in_time"]) for k in decodes]
                    + [f"{r['real']} 場面: " + " / ".join(str(r["open"][k]["in_time_real"]) for k in decodes)]
                    for l, r in res.items()]),
         "",
         LR._table(["走行", "読み方", "目標が 1 ステップで 2 m/s 以上落ちた回数", "同 (回/km)", "6 m/s² 以上の減速 (ステップ)",
                    "空いた道: モデルの目標 / 手本の目標", "空いた道: 速度 / 手本の目標"],
                   [[l, r["decode"], str(r["falls"]), f(r["falls_per_km"], 1), str(r["hard_steps"]), f(r["free_raw_ratio"], 3),
                     f(r["free_v_ratio"], 3)] for l, r in res.items()])]
    return "\n".join(L) + "\n"


def events_markdown(runs_by_label, also=("mean", "q30"), late=3.0):
    """--events: one row per give-way stop of every run, with the delay the decodes `also` would have had on the same
    rows (open loop) and the stop probability p[0] at its start and at most in its first `late` s."""
    f = lambda d: "止まらないまま" if d is None else f"{d:.1f}"
    rows = []
    for label, runs in runs_by_label.items():
        for r in runs:
            if r["probs"] is None:
                continue
            other = [dict((i, d) for i, d, _ in stop_events(r, target(r, k))) for k in also]
            for i, d, hold in stop_events(r, r["tm"]):
                p = r["probs"][i:i + int(round(late / LR.DT)) + 1, 0]
                rows.append([label, str(r["episode"]), f"{r['t'][i]:.1f}", r["reason"][i], f"{r['v'][i]:.1f}", f"{hold:.1f}",
                             f(d), f"{p[0]:.2f}", f"{p.max():.2f}"] + [f(o[i]) for o in other]
                            + ["遅れ" if d is None or d > late else ""])
    return LR._table(["走行", "ルート", "時刻 (s)", "手本の理由", "速度 (m/s)", "手本が止まっていた時間 (s)", "遅れ (s)", "始まりの p[0]",
                      f"最初の {late:g} 秒の p[0] の最大"] + [f"{k} で読むと (s)" for k in also] + [f"{late:g} 秒超"], rows) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", metavar="DIR[,DIR...]", help="evaluate.py --long_log folders of a model's runs")
    ap.add_argument("--labels", nargs="+", default=None, help="one name per run (default: the first folder's name)")
    ap.add_argument("--decodes", nargs="+", default=list(DECODES), help="the decodes of the open-loop part")
    ap.add_argument("--late", type=float, default=3.0, help="s: a stop within this is in time")
    ap.add_argument("--real", type=float, default=1.0, help="s: the expert holds at least this long, else a flicker")
    ap.add_argument("--p0", type=float, default=0.2, help="the stop probability that counts as the head seeing the stop")
    ap.add_argument("--json", default=None, metavar="FILE", help="write the counts here")
    ap.add_argument("--doc", default=None, metavar="FILE", help="put the tables between this document's markers")
    ap.add_argument("--name", default="decode_replay", help="--doc: the markers' name (long_report.into_doc)")
    ap.add_argument("--events", action="store_true",
                    help="instead of the counts, one row per give-way stop (with the delay of mean and q30 on the same rows)")
    args = ap.parse_args()
    labels = args.labels or [os.path.basename(d.split(",")[0].rstrip("/\\")) for d in args.dirs]
    if len(labels) != len(args.dirs):
        ap.error("--labels: one per run")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.events:
        md = events_markdown({l: load(d) for l, d in zip(labels, args.dirs)}, late=args.late)
        print(md)
        if args.doc:
            LR.into_doc(args.doc, args.name, md)
        return
    res = {l: summary(load(d), args.decodes, args.late, args.real, args.p0) for l, d in zip(labels, args.dirs)}
    md = markdown(labels, res, args.late, args.real, args.p0)
    print(md)
    if args.json:
        with open(args.json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"labels": labels, "dirs": dict(zip(labels, args.dirs)), "late": args.late, "real": args.real,
                       "p0": args.p0, "runs": res}, fh, indent=1, ensure_ascii=False)
    if args.doc:
        LR.into_doc(args.doc, args.name, md)


if __name__ == "__main__":
    main()
