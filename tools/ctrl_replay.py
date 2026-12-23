"""Replay of the speed controller (docs/longitudinal.md L3): would its options have braked later on a recorded run?

    uv run python tools/ctrl_replay.py runs/long/l1/s1_mc runs/long/l1/s2_mc --ctrl_jerk 3 6 3.5 --soft_stop 1.0 1.0 0.1

Each DIR is a run of evaluate.py --long_log. Open loop: the target speed that reached the controller (after the safety
layers; the expert's own when it drove) and the speed of every step go through keisim.control.SpeedController twice,
as the run had it and with the options given here. The first must give the recorded pedals back (the check that is
printed: the log's numbers are rounded, so within about 0.002; a run that had the jerk limit itself can differ more
on a single step, where the rounding puts what the controller asks for on the other side of the limit's pass
level). Then, for every braking episode of the recorded run (the controller asked for more than 0.5 m/s^2 of
deceleration for 0.2 s or longer with the car moving), over its first second:
  speed not shed: the sum over the steps of how much less deceleration the options ask for, times dt (m/s);
  as a delay: that speed over the mean deceleration the run asked for in that second (s).
The episodes are grouped by the expert's reason in that second (pedestrian: pedestrian crosswalk; give way: yield
crossing stop_sign junction_blocked; then red_light, vehicle, other).
An upper estimate: in the car the speed would fall more slowly and raise what the controller asks for; here it sees
the recorded speed. What the options change after the first second (a stop that ends softer) is not counted.

With --overrun nothing is replayed. The runs are read as they are for the other side of the jerk limit, the release
of the brake: the stretches (0.2 s or longer, the car moving) where the target is 0.3 m/s or more above the speed and
the recorded pedals still ask for more than 1 m/s^2 of deceleration. Without the limit there are none (the PI
controller lets go at once); with it the brake comes off at j_up, and the car loses speed it was not asked to lose,
down to a stand in some.

    uv run python tools/ctrl_replay.py runs/long/l1/s1_mc runs/long/l3/s1_mc_bc --overrun
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_report                                   # noqa: E402
from keisim.control import SpeedController           # noqa: E402
from keisim.vehicle import EgoVehicle                # noqa: E402

PED = ("pedestrian", "crosswalk")
GROUPS = (("all", "すべて"), ("ped", "歩行者・横断歩道"), ("give", "譲れ・止まれ"), ("red_light", "赤信号"),
          ("vehicle", "先行車"), ("other", "そのほか"))


def asked(pedals, v):
    """The acceleration a (throttle, brake) pair asks for at speed v (the inverse of the controller's last lines)."""
    return pedals[0] * EgoVehicle.max_accel(v) - pedals[1] * EgoVehicle.B_MAX - EgoVehicle.resistance(v)


def replay(target, v, dt, jerk=None, soft_stop=None):
    """The controller's (throttle, brake) for every step of the recorded target and speed."""
    sc = SpeedController(jerk=jerk, soft_stop=soft_stop)
    return np.array([sc(float(t), float(x), dt) for t, x in zip(target, v)]).reshape(-1, 2)


def group(reasons):
    rs = set(reasons)
    if rs & set(PED):
        return "ped"
    if rs & set(long_report.GIVE):
        return "give"
    return "red_light" if "red_light" in rs else "vehicle" if "vehicle" in rs else "other"


def episodes(r, dt, jerk, soft_stop, a_brake=0.5, window=10):
    """-> (the largest difference between the replayed and the recorded pedals, the braking episodes as dicts)."""
    target = r["tm"] if r["model"] else r["te"]
    own = r["args"]
    base = replay(target, r["v"], dt, tuple(own["ctrl_jerk"]) if own.get("ctrl_jerk") else None,
                  tuple(own["soft_stop"]) if own.get("soft_stop") else None)
    opt = replay(target, r["v"], dt, jerk, soft_stop)
    diff = float(np.abs(base - r["act"][:, 1:]).max()) if r["n"] else 0.0
    ab = np.array([asked(p, x) for p, x in zip(base, r["v"])])
    ao = np.array([asked(p, x) for p, x in zip(opt, r["v"])])
    out = []
    for s, e in long_report.segments((ab < -a_brake) & (r["v"] > 0.5), 2):
        w = slice(s, min(e, s + window))
        short = float(np.clip(ao[w] - ab[w], 0.0, None).sum() * dt)
        mean = float(-ab[w].mean())
        out.append({"town": r["town"], "episode": r["episode"], "t": float(r["t"][s]), "group": group(r["reason"][w]),
                    "v0": float(r["v"][s]), "peak": float(-ab[s:e].min()), "short": short, "delay": short / mean})
    return diff, out


def overruns(r, margin=0.3, a_brake=1.0):
    """The stretches of a recorded run where the target is above the speed and the pedals still brake, as dicts."""
    target = r["tm"] if r["model"] else r["te"]
    v, n = r["v"], r["n"]
    a = np.array([asked(p, x) for p, x in zip(r["act"][:, 1:], v)])
    out = []
    for s, e in long_report.segments((target > v + margin) & (a < -a_brake) & (v > long_report.V_REST), 2):
        out.append({"town": r["town"], "episode": r["episode"], "t": float(r["t"][s]), "dur": (e - s) * long_report.DT,
                    "lost": float(v[s] - v[min(e, n - 1)]), "stood": bool((v[s:e + 3] < long_report.V_REST).any())})
    return out


def overrun_summary(eps, moving):
    x = lambda k: np.array([e[k] for e in eps])
    st = lambda k: {"median": float(np.median(x(k))), "p90": float(np.quantile(x(k), 0.9)), "max": float(x(k).max())} if eps else None
    return {"n": len(eps), "steps_share": float(sum(round(e["dur"] / long_report.DT) for e in eps) / max(moving, 1)),
            "dur": st("dur"), "lost": st("lost"), "stood": int(sum(e["stood"] for e in eps))}


def overrun_markdown(labels, res):
    f = lambda d, nd: "—" if d is None else f"{d['median']:.{nd}f} / {d['p90']:.{nd}f} / {d['max']:.{nd}f}"
    out = ["| 走行 | 回数 | 動いているステップに占める割合 | 長さ (s) | その間に落ちた速度 (m/s) | 止まってしまった回数 |", "|---|---:|---:|---:|---:|---:|"]
    for l in labels:
        o = res[l]["overrun"]
        out.append(f"| {l} | {o['n']} | {100 * o['steps_share']:.2f} % | {f(o['dur'], 1)} | {f(o['lost'], 2)} | {o['stood']} |")
    return "\n".join(out) + "\n"


def summary(eps):
    res = {}
    for g, _ in GROUPS:
        E = [e for e in eps if g == "all" or e["group"] == g]
        row = {"n": len(E)}
        for k in ("short", "delay"):
            x = np.array([e[k] for e in E])
            row[k] = {"median": float(np.median(x)), "p90": float(np.quantile(x, 0.9)), "max": float(x.max())} if len(x) else None
        res[g] = row
    return res


def markdown(labels, res):
    f = lambda d: "—" if d is None else f"{d['median']:.2f} / {d['p90']:.2f} / {d['max']:.2f}"
    rows = [[name] + [x for l in labels for x in (str(res[l]["groups"][g]["n"]), f(res[l]["groups"][g]["short"]),
                                                   f(res[l]["groups"][g]["delay"]))] for g, name in GROUPS]
    head = ["ブレーキの場面（手本の理由）"] + [x for l in labels for x in (f"{l}: 回数", f"{l}: 落とし残す速度 (m/s)", f"{l}: 遅れに直すと (s)")]
    out = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="+", metavar="DIR", help="folders of evaluate.py --long_log")
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--ctrl_jerk", nargs="+", type=float, default=None, metavar="X", help="J_UP J_DN A_PASS [J_REL]")
    ap.add_argument("--soft_stop", nargs=3, type=float, default=None, metavar=("V_SOFT", "A_SOFT", "V_HOLD"))
    ap.add_argument("--out", default=None, help="write the numbers to this JSON")
    ap.add_argument("--episodes", action="store_true", help="with --out: every braking episode too")
    ap.add_argument("--overrun", action="store_true",
                    help="no replay: where the runs still brake with the target back above the speed")
    args = ap.parse_args()
    labels = args.labels or [os.path.basename(os.path.normpath(d)) for d in args.dirs]
    if len(labels) != len(args.dirs):
        raise SystemExit("--labels: one per DIR")
    if args.ctrl_jerk and len(args.ctrl_jerk) not in (3, 4):
        raise SystemExit("--ctrl_jerk: J_UP J_DN A_PASS [J_REL]")
    jerk = tuple(args.ctrl_jerk) if args.ctrl_jerk else None
    soft = tuple(args.soft_stop) if args.soft_stop else None
    res = {}
    if args.overrun:
        for d, l in zip(args.dirs, labels):
            runs = long_report.load_dir(d)
            eps = [e for r in runs for e in overruns(r)]
            res[l] = {"dir": d, "overrun": overrun_summary(eps, sum(int((r["v"] > long_report.V_REST).sum()) for r in runs))}
            if args.episodes:
                res[l]["episodes"] = eps
        md = "長さと落ちた速度は「中央値 / p90 / 最大」。\n\n" + overrun_markdown(labels, res)
        sys.stdout.buffer.write(md.encode("utf-8"))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({"runs": res}, f, ensure_ascii=False, indent=1)
        return
    for d, l in zip(args.dirs, labels):
        diff, eps, steps = 0.0, [], 0
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            r = long_report.load_run(p)
            dd, ee = episodes(r, json.load(open(p))["dt"], jerk, soft)
            diff, eps, steps = max(diff, dd), eps + ee, steps + r["n"]
        if not steps:
            raise SystemExit(f"{d}: no TOWN_EP.json (evaluate.py --long_log {d})")
        res[l] = {"dir": d, "steps": steps, "pedals_max_abs_diff": diff, "groups": summary(eps)}
        if args.episodes:
            res[l]["episodes"] = eps
        print(f"{l}: {steps} steps, {len(eps)} braking episodes; the replay of the run's own controller is within "
              f"{diff:.4f} of the recorded pedals")
    md = (f"落とし残す速度と遅れは「中央値 / p90 / 最大」。ジャーク制限 {jerk}、止まり際 {soft}。\n\n" + markdown(labels, res))
    sys.stdout.buffer.write(("\n" + md).encode("utf-8"))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"ctrl_jerk": jerk, "soft_stop": soft, "runs": res}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
