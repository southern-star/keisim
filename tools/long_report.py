"""Longitudinal report (docs/longitudinal.md): how hard the expert and the model brake, accelerate and jerk, how the
car follows, how far the model's target speed is from the expert's, and what its speed distribution says. Reads the
logs of evaluate.py --long_log.

    uv run --with matplotlib python tools/long_report.py runs/long/l1/s1_expert runs/long/l1/s1_mc \
        --labels expert Mc --name s1 --out docs/longitudinal

Each DIR is one run (a folder of TOWN_EP.json, the same routes in every DIR). How the routes ended, sections A
(comfort) and B (following: tools/follow_analyze.py's metrics) are made for every DIR, C (the model's target against
the expert's) and D (the speed distribution) for the DIRs an agent drove. With --compare a table of the main numbers
comes first, one row per DIR, with the change against the first DIR (the candidates of L2 against the baseline). Output: OUT/NAME.json (every number), OUT/NAME.md (the tables) and,
with matplotlib, OUT/NAME_*.png. With --doc FILE the tables go into FILE instead of OUT/NAME.md, between the lines
<!-- long_report NAME --> and <!-- /long_report NAME --> (put at its end when they are not there yet).

How things are measured (dt = 0.1 s, the control step):
  acceleration a[i] = (v[i+1] - v[i]) / dt, the one the action of step i gave; jerk = its difference / dt.
  moving step: the car moves at its start or its end (v > 0.05 m/s). Percentiles and the jerk's RMS are over these,
    so that a run with more standing does not look smoother.
  stop event: the car comes to rest (v < 0.05) from more than 3 m/s. Its braking starts at the last step before
    which the car did not slow (a > -0.2 m/s^2) for 0.5 s. "last 0.5 s": the hardest braking of the five steps
    that end at rest (the jolt of the stop).
  start event: from rest to 20 km/h without standing again.
  spike of a target speed: it falls 1.5 m/s or more and comes back up 1.5 m/s or more (or the other way round),
    all within 1 s.
  red light stop: the first rest with the expert's reason red_light at red or yellow. d: front bumper to the stop
    line; the expert's own point is TL_MARGIN before the line. creep: how far the car moved from there while the
    light stayed red or yellow.
  start at green: the car stands, the expert's reason was red_light, the light turns green and no vehicle is within
    8 m ahead -> the time until the car moves faster than 0.5 m/s (30 s or more: counted as not started).
  standing where the expert would cruise: of the steps in a stretch of 3 s or more with the expert's reason cruise,
    the share at rest (a safety layer or the model itself keeps the car where the expert's plan drives).
  quantile decode of the speed head: bin k's mass spread evenly over k - 0.5 .. k + 0.5 m/s, read at the quantile
    (below 0: 0). The median of a clean two-hot label is then within 0.07 m/s of the label, and "q30 is at most
    0.5 m/s" is the same as "p[0] is at least 0.3".
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import follow_analyze  # noqa: E402
from keisim.config import TL_NAMES  # noqa: E402
from keisim.expert import TL_MARGIN  # noqa: E402
from keisim.vehicle import EgoVehicle  # noqa: E402

DT = 0.1
V_REST = 0.05                    # m/s: below this the car stands
TL_STOP = (TL_NAMES.index("red"), TL_NAMES.index("yellow"))
GIVE = ("yield", "crossing", "stop_sign", "junction_blocked")       # hold_delay_report.py's group "give"
# what the car stopped for (the expert's reason at rest) -> the tables' groups
STOP_GROUPS = {"vehicle": "vehicle", "red_light": "red_light", "pedestrian": "people", "crosswalk": "people",
               "bicycle": "people", **{k: "give" for k in GIVE}}
GROUP_ORDER = ("all", "vehicle", "red_light", "give", "people", "other")
QUANTILES = (0.5, 0.4, 0.3, 0.2)


# ------------------------------------------------------------------------------------------------- reading the logs
def load_run(path):
    """One route's --long_log file -> arrays by column (None -> nan), with a and j (the acceleration and jerk)."""
    d = json.load(open(path))
    K = {k: i for i, k in enumerate(d["keys"])}
    R = d["rows"]
    col = lambda k: [r[K[k]] for r in R]
    num = lambda k: np.array([np.nan if x is None else x for x in col(k)], float)
    r = {"path": path, "town": d["result"]["town"], "episode": d["result"]["episode"], "status": d["result"]["status"],
         "result": d["result"], "args": d.get("args", {}), "stops": d.get("stops", []), "s_start": d.get("s_start"),
         "n": len(R)}
    for k, name in (("t", "t"), ("s", "s"), ("v", "v"), ("target_expert", "te"), ("gap", "gap"), ("lead_v", "lv"),
                    ("target_model", "tm"), ("target_raw", "tr"), ("yield_tta", "tta")):
        r[name] = num(k)
    r["act"] = np.array(col("action"), float).reshape(-1, 3)
    r["reason"] = np.array(col("reason"), dtype=object)
    r["tl"] = np.array(col("tl_gt"), int)
    r["lo"] = np.array(col("lead_o"), int)
    r["held"] = np.array([h if h is not None else [0, 0, 0] for h in col("held")], int).reshape(-1, 3)
    probs = col("speed_probs")
    r["probs"] = np.array(probs, float) if probs and probs[0] is not None else None
    r["model"] = bool(len(R)) and bool(np.isfinite(r["tr"]).any())
    r["a"] = np.diff(r["v"]) / DT
    r["j"] = np.diff(r["a"]) / DT
    return r


def load_dir(d):
    runs = [load_run(p) for p in sorted(glob.glob(os.path.join(d, "*.json")))]
    if not runs:
        raise SystemExit(f"{d}: no TOWN_EP.json (evaluate.py --long_log {d})")
    return runs


# ---------------------------------------------------------------------------------------------------------- events
def _absmax(x):
    return float(np.abs(x).max()) if len(x) else 0.0


def stop_events(r, v_from=3.0, quiet=5, a_quiet=-0.2):
    """The stops from more than v_from m/s (see the module's text), as dicts."""
    v, a, j = r["v"], r["a"], r["j"]
    out = []
    for k in range(1, len(v)):
        if not (v[k] < V_REST <= v[k - 1]):
            continue
        i = k - 1                                   # a[i]: over step i -> i + 1; a[k - 1] brings the car to rest
        while i > 0 and v[i - 1] >= V_REST and not np.all(a[max(i - quiet, 0):i] > a_quiet):
            i -= 1
        if v[i] <= v_from:
            continue
        dur = (k - i) * DT
        out.append({"t": float(r["t"][k]), "reason": str(r["reason"][k]), "v0": float(v[i]), "dur": dur,
                    "dist": float(r["s"][k] - r["s"][i]), "mean_decel": float((v[i] - v[k]) / dur),
                    "max_decel": float(-a[i:k].min()), "last_decel": float(-a[max(k - 5, i):k].min()),
                    # the jerks into and between the braking's steps (the one of coming to rest is left to
                    # last_decel)
                    "max_jerk": _absmax(j[max(i - 1, 0):k - 1]), "i0": i, "k": k})
    return out


def start_events(r, v_to=20 / 3.6):
    """The starts from rest to v_to m/s without standing again, as dicts."""
    v, a, j = r["v"], r["a"], r["j"]
    out, n = [], len(v)
    for i in range(n - 1):
        if not (v[i] < V_REST <= v[i + 1]):
            continue
        for m in range(i + 1, n):
            if v[m] < V_REST:
                break
            if v[m] >= v_to:
                out.append({"t": float(r["t"][i]), "dur": (m - i) * DT, "max_accel": float(a[i:m].max()),
                            "max_jerk": _absmax(j[max(i - 1, 0):m - 1])})
                break
    return out


def spikes(x, depth=1.5, win=10):
    """How many times x falls `depth` or more and comes back up `depth` or more (or the other way round), all
    within `win` steps. Turning points less than `win` steps apart count as one."""
    x = np.asarray(x, float)
    n = len(x)
    hit = np.zeros(n, bool)
    for a in range(1, win):
        for b in range(1, win - a + 1):
            if n <= a + b:
                continue
            mid, left, right = x[a:n - b], x[:n - b - a], x[a + b:]
            with np.errstate(invalid="ignore"):
                hit[a:n - b] |= ((left - mid >= depth) & (right - mid >= depth)) | \
                                ((mid - left >= depth) & (mid - right >= depth))
    idx = np.flatnonzero(hit)
    return 0 if not len(idx) else 1 + int(np.sum(np.diff(idx) >= win))


def red_stops(r, ego_len=EgoVehicle.LENGTH):
    """The first rest at each red or yellow light the expert's plan stops for: (d = front bumper to the stop line (m),
    creep = how far the car moved from there while the light stayed red or yellow and the line was not passed)."""
    v, s, tl = r["v"], r["s"], r["tl"]
    front = s + ego_len / 2
    lines = sorted(float(x[0]) for x in r["stops"])
    out, done = [], set()
    for k in range(1, len(v)):
        if not (v[k] < V_REST <= v[k - 1]) or r["reason"][k] != "red_light" or tl[k] not in TL_STOP:
            continue
        line = next((x for x in lines if x > front[k] - 1.0), None)
        if line is None or line in done:
            continue
        done.add(line)
        m = k
        while m + 1 < len(v) and tl[m + 1] in TL_STOP and front[m + 1] <= line + 0.5:
            m += 1
        out.append((line - float(front[k]), float(s[k:m + 1].max() - s[k])))
    return out


def green_starts(r, near=8.0, v_go=0.5, cap=300):
    """The starts at a light that turns green (the module's text): seconds until the car moves, None where it has
    not within cap steps or the route ends first."""
    v, tl, out = r["v"], r["tl"], []
    green = TL_NAMES.index("green")
    for k in range(1, r["n"]):
        if not (tl[k] == green and tl[k - 1] in TL_STOP and v[k] < V_REST and r["reason"][k - 1] == "red_light"):
            continue
        if np.isfinite(r["gap"][k]) and r["gap"][k] < near:
            continue
        hit = np.flatnonzero(v[k:k + cap] > v_go)
        out.append(float(hit[0] * DT) if len(hit) else None)
    return out


def segments(mask, min_len):
    """(start, end) of the runs of True in mask at least min_len long (end exclusive)."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    edges = np.flatnonzero(m[1:] != m[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_len]


def quantile_decode(p, q):
    """The speed head's probabilities (N, bins of 1 m/s from 0) read at quantile q (the module's text)."""
    p = np.asarray(p, float)
    c = np.cumsum(p, 1) / p.sum(1, keepdims=True)
    k = np.minimum((c < q).sum(1), p.shape[1] - 1)
    rows = np.arange(len(p))
    below = np.where(k > 0, c[rows, np.maximum(k - 1, 0)], 0.0)
    mass = np.maximum(c[rows, k] - below, 1e-9)
    return np.maximum(k - 0.5 + (q - below) / mass, 0.0)


# -------------------------------------------------------------------------------------------------------- sections
def _q(x, p):
    x = np.asarray(x, float)
    return float(np.percentile(x, p)) if len(x) else None


def _stats(x):
    return {"n": int(len(x)), "median": _q(x, 50), "p90": _q(x, 90), "max": float(np.max(x)) if len(x) else None}


NOT_COLLISIONS = ("red_light", "crosswalk", "off_road")       # KeiEnv's other infraction types are collisions
STUCK = ("blocked", "timeout")


def outcome(runs):
    """How the routes of one run ended, from each log's result."""
    status, inf = {}, {}
    for r in runs:
        res = r["result"]
        status[res["status"]] = status.get(res["status"], 0) + 1
        for i in res.get("infractions", []):
            inf[i["type"]] = inf.get(i["type"], 0) + 1
    dist = sum(float(r["result"].get("distance", 0.0)) for r in runs)
    time = sum(float(r["result"].get("time", 0.0)) for r in runs)
    return {"routes": len(runs), "status": status, "infractions": inf,
            "DS": float(np.mean([r["result"].get("DS", np.nan) for r in runs])),
            "collisions": sum(n for k, n in inf.items() if k not in NOT_COLLISIONS),
            "red_lights": inf.get("red_light", 0), "stuck": sum(status.get(k, 0) for k in STUCK),
            "stuck_routes": [f"{r['town']}:{r['episode']}" for r in runs if r["result"]["status"] in STUCK],
            "km": dist / 1000, "time_s": time, "mean_speed_kmh": 3.6 * dist / max(time, 1e-9)}


def comfort(runs):
    """Section A for one run."""
    A, J, J_all, km, steps, moving, switches = [], [], [], 0.0, 0, 0, 0
    stops, starts = [], []
    hard = {g: 0 for g in GROUP_ORDER[1:]}       # the moving steps braking harder than 3 m/s^2, by the expert's reason
    hard_zero = 0                                # ... of them with the driver's target at 0 (the controller's stop branch)
    for r in runs:
        if r["n"] < 3:
            continue
        v, a, j = r["v"], r["a"], r["j"]
        mov = (v[:-1] > V_REST) | (v[1:] > V_REST)
        A.append(a[mov])
        h = np.flatnonzero(mov & (a < -3.0))
        for i in h:
            hard[STOP_GROUPS.get(r["reason"][i], "other")] += 1
        hard_zero += int(np.sum((r["tm"] if r["model"] else r["te"])[h] < 0.05))
        J.append(j[mov[:-1] | mov[1:]])
        J_all.append(j)
        km += float(v.sum() * DT / 1000)
        steps += len(v)
        moving += int(mov.sum())
        thr, brk = r["act"][:, 1] > 0.05, r["act"][:, 2] > 0.05          # as tools/follow_analyze.py
        mode = np.where(brk, -1, np.where(thr, 1, 0))
        nz = mode[mode != 0]
        switches += int(np.sum(nz[1:] != nz[:-1]))
        stops += [{**e, "town": r["town"], "episode": r["episode"]} for e in stop_events(r)]
        starts += [{**e, "town": r["town"], "episode": r["episode"]} for e in start_events(r)]
    A, J, J_all = (np.concatenate(x) if x else np.zeros(0) for x in (A, J, J_all))
    dec, acc = -A[A < -0.3], A[A > 0.3]
    out = {"routes": len(runs), "km": km, "hours": steps * DT / 3600, "moving_share": moving / max(steps, 1),
           "decel": {"p50": _q(dec, 50), "p90": _q(dec, 90), "p99": _q(dec, 99), "max": float(dec.max()) if len(dec) else None,
                     "share_over_2": float(np.mean(A < -2.0)) if len(A) else None,
                     "share_over_3": float(np.mean(A < -3.0)) if len(A) else None},
           "accel": {"p90": _q(acc, 90), "p99": _q(acc, 99)},
           "jerk": {"rms": float(np.sqrt(np.mean(J ** 2))) if len(J) else None, "abs_p99": _q(np.abs(J), 99),
                    "share_over_2": float(np.mean(np.abs(J) > 2.0)) if len(J) else None,
                    "rms_all_steps": float(np.sqrt(np.mean(J_all ** 2))) if len(J_all) else None},
           "pedal_switches_per_km": switches / max(km, 1e-9),
           "hard_braking": {"steps": int(sum(hard.values())), "by_reason": hard, "target_zero": hard_zero},
           "stops": {}, "starts": {"n": len(starts), "dur": _stats([e["dur"] for e in starts]),
                                   "max_accel": _stats([e["max_accel"] for e in starts]),
                                   "max_jerk": _stats([e["max_jerk"] for e in starts])}}
    for g in GROUP_ORDER:
        ev = [e for e in stops if g == "all" or STOP_GROUPS.get(e["reason"], "other") == g]
        out["stops"][g] = {"n": len(ev), "per_km": len(ev) / max(km, 1e-9),
                           **{k: _stats([e[k] for e in ev]) for k in ("dur", "dist", "mean_decel", "max_decel",
                                                                     "last_decel", "max_jerk")}}
    out["_stop_events"], out["_start_events"] = stops, starts
    return out


def following(runs):
    """Section B: tools/follow_analyze.py's metrics on the rows in follow_log.py's shape (the target is the one
    after the safety layers, as there)."""
    conv = []
    for r in runs:
        nn = lambda x: None if not np.isfinite(x) else float(x)
        rows = [[float(r["t"][i]), float(r["v"][i]), r["reason"][i], nn(r["gap"][i]),
                 float(r["lv"][i]) if np.isfinite(r["lv"][i]) else 0.0, int(r["lo"][i]), nn(r["tm"][i]),
                 float(r["te"][i]), [float(x) for x in r["act"][i]]] for i in range(r["n"])]
        conv.append({"status": r["status"], "town": r["town"], "episode": r["episode"], "rows": rows})
    conv = [c for c in conv if len(c["rows"]) > 60]
    return follow_analyze.metrics(conv), conv


def versus_expert(runs):
    """Section C for a run an agent drove (and, where they need no model, for the expert's)."""
    model = any(r["model"] for r in runs)
    by_reason, km = {}, 0.0
    d_raw, d_model, d_exp, n_steps = 0.0, 0.0, 0.0, 0
    sp = {"raw": 0, "model": 0, "expert": 0}
    held = np.zeros(3)
    held_any = lowered = 0
    reds, t90, t90_miss, cruise_err, cruise_std, cruise_n, cruise_rest = [], [], 0, 0.0, 0.0, 0, 0
    greens = []
    for r in runs:
        if r["n"] < 3:
            continue
        v, te, tr, tm = r["v"], r["te"], r["tr"], r["tm"]
        km += float(v.sum() * DT / 1000)
        n_steps += r["n"]
        d_exp += float(np.abs(np.diff(te)).sum())
        sp["expert"] += spikes(te)
        if r["model"]:
            for name in set(r["reason"]):
                m = r["reason"] == name
                e = tr[m] - te[m]
                b = by_reason.setdefault(name, [0, 0.0, 0.0])
                b[0] += int(m.sum()); b[1] += float(np.abs(e).sum()); b[2] += float(e.sum())
            d_raw += float(np.abs(np.diff(tr)).sum())
            d_model += float(np.abs(np.diff(tm)).sum())
            sp["raw"] += spikes(tr)
            sp["model"] += spikes(tm)
            held += r["held"].sum(0)
            held_any += int(r["held"].any(1).sum())
            lowered += int((tm < tr - 1e-3).sum())
        reds += red_stops(r)
        greens += green_starts(r)
        cruise = r["reason"] == "cruise"
        # how fast the speed comes up: cruise with a steady target (within 0.2 m/s of its first) for 8 s or more,
        # begun at less than half of it -> the time to 90 % of it
        i = 0
        while i < r["n"]:
            if not cruise[i]:
                i += 1
                continue
            e = i
            while e + 1 < r["n"] and cruise[e + 1] and abs(te[e + 1] - te[i]) <= 0.2:
                e += 1
            if e - i + 1 >= 80 and v[i] < 0.5 * te[i]:
                hit = np.flatnonzero(v[i:e + 1] >= 0.9 * te[i])
                if len(hit):
                    t90.append(float(hit[0] * DT))
                else:
                    t90_miss += 1
            i = e + 1
        for a, b in segments(cruise, 30):
            cruise_err += float(np.abs(v[a:b] - te[a:b]).sum())
            cruise_n += b - a
            cruise_rest += int((v[a:b] < V_REST).sum())
            if r["model"]:
                cruise_std += float(np.std(tr[a:b]) * (b - a))
    n = max(n_steps, 1)
    d = np.array([x[0] for x in reds])
    c = np.array([x[1] for x in reds])
    out = {"km": km, "steps": n_steps, "model": model,
           "flicker": {"expert_mean_abs_step": d_exp / n, "expert_spikes_per_km": sp["expert"] / max(km, 1e-9)},
           "red_stops": {"n": int(len(d)), "d_median": _q(d, 50), "err_median": None if not len(d) else _q(d, 50) - TL_MARGIN,
                         "err_p10": None if not len(d) else _q(d, 10) - TL_MARGIN,
                         "err_p90": None if not len(d) else _q(d, 90) - TL_MARGIN,
                         "past_line": int(np.sum(d < 0)), "creep_median": _q(c, 50), "creep_p90": _q(c, 90),
                         "creep_max": float(c.max()) if len(c) else None, "creep_over_0.5m": int(np.sum(c > 0.5))},
           "speed_up": {"n": len(t90), "median": _q(t90, 50), "p90": _q(t90, 90), "not_reached": t90_miss},
           "green_starts": {"n": len(greens), "not_started": sum(g is None for g in greens),
                            "median": _q([g for g in greens if g is not None], 50),
                            "p90": _q([g for g in greens if g is not None], 90)},
           "cruise": {"steps": cruise_n, "mean_abs_v_minus_target": cruise_err / max(cruise_n, 1),
                      "standing_share": cruise_rest / max(cruise_n, 1)}}
    if model:
        out["by_reason"] = {k: {"steps": b[0], "mae": b[1] / b[0], "bias": b[2] / b[0]}
                            for k, b in sorted(by_reason.items(), key=lambda x: -x[1][0])}
        tot = [sum(b[i] for b in by_reason.values()) for i in range(3)]
        out["by_reason"]["all"] = {"steps": tot[0], "mae": tot[1] / max(tot[0], 1), "bias": tot[2] / max(tot[0], 1)}
        out["flicker"].update({"raw_mean_abs_step": d_raw / n, "model_mean_abs_step": d_model / n,
                               "raw_spikes_per_km": sp["raw"] / max(km, 1e-9),
                               "model_spikes_per_km": sp["model"] / max(km, 1e-9)})
        out["held"] = {"brake": held[0] / n, "red": held[1] / n, "yield": held[2] / n, "any": held_any / n,
                       "target_lowered": lowered / n}
        out["cruise"]["target_raw_std"] = cruise_std / max(cruise_n, 1)
    return out


def distribution(runs):
    """Section D: what other ways to read the speed head would have asked for, on the steps of this run (the car
    drove on the decode in use, so this is an estimate, not a closed-loop result)."""
    P, te, tr, v, reason = [], [], [], [], []
    events = 0
    for r in runs:
        if r["probs"] is None:
            continue
        events += len(segments(np.isin(r["reason"], GIVE) & (r["te"] <= 0.5) & (r["v"] > 1.0), 1))
        P.append(r["probs"]); te.append(r["te"]); tr.append(r["tr"]); v.append(r["v"]); reason.append(r["reason"])
    if not P:
        return None
    P, te, tr, v, reason = np.concatenate(P), np.concatenate(te), np.concatenate(tr), np.concatenate(v), np.concatenate(reason)
    mean = (P * np.arange(P.shape[1])).sum(1) / P.sum(1)
    decodes = {"in_use": tr, "mean": mean, **{f"q{int(q * 100)}": quantile_decode(P, q) for q in QUANTILES}}
    give = np.isin(reason, GIVE) & (te <= 0.5) & (v > 1.0)
    free = (reason == "cruise") & (te >= 5.0)
    used = {r["args"].get("speed_decode") or "mean" for r in runs if r["probs"] is not None}
    out = {"give_steps": int(give.sum()), "give_events": events, "free_steps": int(free.sum()),
           "give_p0_mean": float(P[give, 0].mean()) if give.any() else None, "decodes": {},
           "decode": used.pop() if len(used) == 1 else "mixed"}       # evaluate.py --speed_decode of the run (L4)
    for name, x in decodes.items():
        out["decodes"][name] = {"give_stop_share": float(np.mean(x[give] <= 0.5)) if give.any() else None,
                                "free_slow_share": float(np.mean(x[free] < 0.8 * te[free])) if free.any() else None,
                                "free_mean_ratio": float(np.mean(x[free] / te[free])) if free.any() else None}
        if name == "in_use":     # the stop rule alone: p[0] above a half
            out["decodes"]["p0"] = {"give_stop_share": float(np.mean(P[give, 0] > 0.5)) if give.any() else None,
                                    "free_slow_share": float(np.mean(P[free, 0] > 0.5)) if free.any() else None,
                                    "free_mean_ratio": None}
    return out


# ---------------------------------------------------------------------------------------------------------- tables
def _f(x, nd=2, unit=""):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{nd}f}{unit}"


def _pct(x, nd=1):
    return "—" if x is None else f"{100 * x:.{nd}f} %"


def _table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|"]
                     + ["| " + " | ".join(r) + " |" for r in rows])


GROUP_JA = {"all": "すべて", "vehicle": "先行車", "red_light": "赤信号", "give": "譲れ・止まれ", "people": "歩行者・自転車",
            "other": "その他"}
DECODE_JA = {"in_use": "今のデコード（期待値、p[0] > 0.5 なら 0）", "p0": "p[0] > 0.5 だけ", "mean": "期待値だけ", "q50": "分位点 50 %",
             "q40": "分位点 40 %", "q30": "分位点 30 %", "q20": "分位点 20 %"}


def _decode_ja(k, D):
    """A row's name in section D; the decode in use is the run's own (--speed_decode qNN: that quantile)."""
    used = D.get("decode", "mean")
    if k != "in_use" or used == "mean":
        return DECODE_JA[k]
    return f"この走行のデコード（{DECODE_JA.get(used, used)}、p[0] > 0.5 なら 0）"


def into_doc(path, name, md):
    """Put the tables `md` into the document at `path`, in place of what is between its two marker lines for
    `name` (appended with the markers when the document has none)."""
    a, b = f"<!-- long_report {name} -->", f"<!-- /long_report {name} -->"
    text = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    block = f"{a}\n{md.rstrip()}\n{b}"
    if a in text and b in text:
        text = text[:text.index(a)] + block + text[text.index(b) + len(b):]
    else:
        text = text.rstrip("\n") + ("\n\n" if text.strip() else "") + block + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def compare_table(labels, res):
    """The main numbers of every run, one row each, with the change against the first (the baseline)."""
    base = res[labels[0]]

    def cell(l, get, nd=2, unit=""):
        x, b = get(res[l]), get(base)
        if x is None:
            return "—"
        t = f"{x:.{nd}f}{unit}"
        return t if l == labels[0] or not b else f"{t} ({100 * (x / b - 1):+.0f} %)"

    rows = []
    for l in labels:
        R, A = res[l]["R"], res[l]["A"]
        rows.append([l, cell(l, lambda r: r["A"]["jerk"]["rms"]), cell(l, lambda r: r["A"]["decel"]["p90"]),
                     _f(A["decel"]["p99"]), _pct(A["decel"]["share_over_2"]),
                     f"{_f(A['stops']['all']['last_decel']['median'])} / {_f(A['stops']['all']['last_decel']['p90'])}",
                     _f(A["stops"]["all"]["max_decel"]["median"]), _f(A["starts"]["max_jerk"]["median"], 1),
                     _f(A["pedal_switches_per_km"], 1), _f(R["DS"], 3), str(R["collisions"]), str(R["red_lights"]),
                     str(R["stuck"]), cell(l, lambda r: r["R"]["mean_speed_kmh"], 1), _f(R["time_s"] / 60, 1)])
    return _table(["案", "ジャークの RMS (m/s³)", "減速 p90 (m/s²)", "減速 p99", "2 m/s² 超のステップ",
                   "停止の直前 0.5 秒の最大の減速 中央値 / p90", "停止の最大の減速 中央値", "発進の最大の \\|ジャーク\\| 中央値",
                   "踏み替え (回/km)", "DS", "衝突", "赤信号", "止まったまま", "平均速度 (km/h)", "所要 (分)"], rows)


def markdown(name, labels, res, compare=False):
    L = []
    if compare:
        L.append(f"#### {name}: 案の比較（かっこの中は、先頭の {labels[0]} に対する変化）\n")
        L.append(compare_table(labels, res) + "\n")
    R = [res[l]["R"] for l in labels]
    L.append(f"#### {name}: ルートの結果\n")
    rows = [("結果", [", ".join(f"{k} {v}" for k, v in r["status"].items()) for r in R]),
            ("DS", [_f(r["DS"], 3) for r in R]),
            ("違反（種類ごと）", [", ".join(f"{k} {v}" for k, v in r["infractions"].items()) or "なし" for r in R]),
            ("止まったままのルート", [", ".join(r["stuck_routes"]) or "なし" for r in R]),
            ("走った距離 (km)", [_f(r["km"]) for r in R]),
            ("平均速度 (km/h、止まっている時間を含む)", [_f(r["mean_speed_kmh"], 1) for r in R]),
            ("所要時間の合計 (分)", [_f(r["time_s"] / 60, 1) for r in R])]
    L.append(_table([""] + labels, [[k] + v for k, v in rows]) + "\n")
    A = [res[l]["A"] for l in labels]
    L.append(f"#### {name}: A. 快適さ\n")
    rows = [("ルート数", [str(a["routes"]) for a in A]),
            ("走った距離 (km)", [_f(a["km"]) for a in A]),
            ("動いている時間の割合", [_pct(a["moving_share"]) for a in A]),
            ("減速 p50 / p90 / p99 (m/s²)", [" / ".join(_f(a["decel"][k]) for k in ("p50", "p90", "p99")) for a in A]),
            ("減速の最大 (m/s²)", [_f(a["decel"]["max"]) for a in A]),
            ("減速が 2 m/s² を超えるステップ", [_pct(a["decel"]["share_over_2"]) for a in A]),
            ("減速が 3 m/s² を超えるステップ", [_pct(a["decel"]["share_over_3"]) for a in A]),
            ("加速 p90 / p99 (m/s²)", [" / ".join(_f(a["accel"][k]) for k in ("p90", "p99")) for a in A]),
            ("ジャークの RMS (m/s³)", [_f(a["jerk"]["rms"]) for a in A]),
            ("\\|ジャーク\\| の p99 (m/s³)", [_f(a["jerk"]["abs_p99"]) for a in A]),
            ("\\|ジャーク\\| が 2 m/s³ を超えるステップ", [_pct(a["jerk"]["share_over_2"]) for a in A]),
            ("踏み替え (回/km)", [_f(a["pedal_switches_per_km"], 1) for a in A])]
    L.append(_table(["（動いているステップで）"] + labels, [[k] + v for k, v in rows]))
    L.append("\n減速が 3 m/s² を超えるステップの内訳（そのステップでの手本の理由。「目標が 0」は、運転している側の目標速度が "
             "0.05 m/s 未満で、制御器が停止の枝に入っているステップ）:\n")
    rows = []
    for l, a in zip(labels, A):
        h = a["hard_braking"]
        n = max(h["steps"], 1)
        rows.append([l, str(h["steps"])] + [_pct(h["by_reason"][g] / n, 0) for g in GROUP_ORDER[1:]] + [_pct(h["target_zero"] / n, 0)])
    L.append(_table(["運転", "ステップ"] + [GROUP_JA[g] for g in GROUP_ORDER[1:]] + ["目標が 0"], rows))
    L.append("\n停止イベント（3 m/s 超から停止まで）。値は中央値 / 90 パーセンタイル。\n")
    rows = []
    for g in GROUP_ORDER:
        for l, a in zip(labels, A):
            s = a["stops"][g]
            if not s["n"]:
                continue
            two = lambda k, nd=2: f"{_f(s[k]['median'], nd)} / {_f(s[k]['p90'], nd)}"
            rows.append([GROUP_JA[g], l, str(s["n"]), two("dur", 1), two("dist", 1), two("mean_decel"), two("max_decel"),
                         two("last_decel"), two("max_jerk", 1)])
    L.append(_table(["止まった理由", "運転", "回数", "時間 (s)", "距離 (m)", "平均の減速", "最大の減速", "直前 0.5 秒の最大の減速",
                     "最大の \\|ジャーク\\|"], rows))
    L.append("\n発進イベント（停止から 20 km/h まで、途中で止まらなかったもの）。値は中央値 / 90 パーセンタイル。\n")
    rows = []
    for l, a in zip(labels, A):
        s = a["starts"]
        two = lambda k, nd=2: f"{_f(s[k]['median'], nd)} / {_f(s[k]['p90'], nd)}"
        rows.append([l, str(s["n"]), two("dur", 1), two("max_accel"), two("max_jerk", 1)])
    L.append(_table(["運転", "回数", "所要時間 (s)", "最大の加速 (m/s²)", "最大の \\|ジャーク\\| (m/s³)"], rows))

    B = [res[l]["B"] for l in labels]
    L.append(f"\n#### {name}: B. 追従（`tools/follow_analyze.py` の `metrics()`）\n")
    g = lambda b, *ks: _dig(b, ks)
    rows = [("結果", [", ".join(f"{k} {v}" for k, v in b["status"].items()) for b in B]),
            ("先行車がいるステップの割合", [_pct(b["follow_share"]) for b in B]),
            ("車間時間 p5 / 中央値 (s)", [f"{_f(g(b, 'headway_s', 'p5'))} / {_f(g(b, 'headway_s', 'median'))}" for b in B]),
            ("車間時間が 1 秒未満の割合", [_pct(g(b, "headway_s", "lt_1s")) for b in B]),
            ("動いているときの最小の車間 (m)", [_f(b["min_gap_m"]) for b in B]),
            ("止まったときの車間 p5 / 中央値 (m)", [f"{_f(g(b, 'standstill_gap_m', 'p5'))} / {_f(g(b, 'standstill_gap_m', 'median'))}" for b in B]),
            ("TTC の最小 / 2 秒未満の割合", [f"{_f(g(b, 'ttc_s', 'min'))} s / {_pct(g(b, 'ttc_s', 'lt_2s'))}" for b in B]),
            ("減速 p99 / 加速 p99 (m/s²)", [f"{_f(b['decel_p99_ms2'])} / {_f(b['accel_p99_ms2'])}" for b in B]),
            ("ジャークの RMS（全ステップ、中心差分）", [_f(b["jerk_rms"]) for b in B]),
            ("踏み替え (回/km)", [_f(b["pedal_switches_per_km"], 1) for b in B]),
            ("先行車のブレーキへの反応 中央値 / p90 (s)、回数", [f"{_f(g(b, 'reaction_lag_s', 'median'))} / {_f(g(b, 'reaction_lag_s', 'p90'))}、{g(b, 'reaction_lag_s', 'n')}" for b in B]),
            ("発進の遅れ 中央値 / p90 (s)、回数", [f"{_f(g(b, 'startup_delay_s', 'median'))} / {_f(g(b, 'startup_delay_s', 'p90'))}、{g(b, 'startup_delay_s', 'n')}" for b in B]),
            ("追従中の目標速度の MAE / 偏り (m/s)", [f"{_f(g(b, 'target_vs_expert_when_following', 'mae_ms'))} / {_f(g(b, 'target_vs_expert_when_following', 'bias_ms'))}"
                                           if "target_vs_expert_when_following" in b else "—" for b in B])]
    L.append(_table([""] + labels, [[k] + v for k, v in rows]))

    L.append(f"\n#### {name}: C. 手本との差\n")
    C = [res[l]["C"] for l in labels]
    rows = [("手本の目標の \\|Δ\\| の平均 (m/s/ステップ)", [_f(c["flicker"]["expert_mean_abs_step"], 3) for c in C]),
            ("モデルの目標（安全層の前）の \\|Δ\\| の平均", [_f(c["flicker"].get("raw_mean_abs_step"), 3) for c in C]),
            ("モデルの目標（安全層のあと）の \\|Δ\\| の平均", [_f(c["flicker"].get("model_mean_abs_step"), 3) for c in C]),
            ("1 秒以内に 1.5 m/s 以上振れて戻る: 手本の目標 (回/km)", [_f(c["flicker"]["expert_spikes_per_km"], 1) for c in C]),
            ("同: モデルの目標（安全層の前）", [_f(c["flicker"].get("raw_spikes_per_km"), 1) for c in C]),
            ("同: モデルの目標（安全層のあと）", [_f(c["flicker"].get("model_spikes_per_km"), 1) for c in C]),
            ("安全層が抑えたステップ: brake / red / yield", [" / ".join(_pct(c["held"][k]) for k in ("brake", "red", "yield")) if c["model"] else "—" for c in C]),
            ("安全層で目標が下がったステップ", [_pct(c["held"]["target_lowered"]) if c["model"] else "—" for c in C]),
            ("赤信号で止まった回数", [str(c["red_stops"]["n"]) for c in C]),
            ("前バンパーから停止線まで、中央値 (m)", [_f(c["red_stops"]["d_median"]) for c in C]),
            (f"手本の止まる点（線の {TL_MARGIN:g} m 手前）との差 p10 / 中央値 / p90 (m、+ は手前)",
             [" / ".join(_f(c["red_stops"][k]) for k in ("err_p10", "err_median", "err_p90")) for c in C]),
            ("停止線を越えて止まった回数", [str(c["red_stops"]["past_line"]) for c in C]),
            ("赤か黄のあいだに進んだ距離 中央値 / p90 / 最大 (m)", [" / ".join(_f(c["red_stops"][k]) for k in ("creep_median", "creep_p90", "creep_max")) for c in C]),
            ("そのうち 0.5 m を超えた回数", [str(c["red_stops"]["creep_over_0.5m"]) for c in C]),
            ("青になってから動き出すまで 中央値 / p90 (s)、回数、30 秒動かず", [f"{_f(c['green_starts']['median'])} / {_f(c['green_starts']['p90'])}、{c['green_starts']['n']}、{c['green_starts']['not_started']}" for c in C]),
            ("速度の立ち上がり（目標の 90 % まで）中央値 / p90 (s)、回数、届かず", [f"{_f(c['speed_up']['median'], 1)} / {_f(c['speed_up']['p90'], 1)}、{c['speed_up']['n']}、{c['speed_up']['not_reached']}" for c in C]),
            ("cruise が 3 秒以上続く区間で止まっていたステップ", [_pct(c["cruise"]["standing_share"]) for c in C]),
            ("cruise が 3 秒以上続く区間の \\|v − 手本の目標\\| の平均 (m/s)", [_f(c["cruise"]["mean_abs_v_minus_target"]) for c in C]),
            ("同じ区間でのモデルの目標（安全層の前）の標準偏差 (m/s)", [_f(c["cruise"].get("target_raw_std")) for c in C])]
    L.append(_table([""] + labels, [[k] + v for k, v in rows]))
    for l, c in zip(labels, C):
        if not c["model"]:
            continue
        L.append(f"\n理由ごとの目標速度の差（{l}、安全層の前の目標 − 手本の目標、そのステップでの手本の理由で分けた）:\n")
        L.append(_table(["手本の理由", "ステップ", "MAE (m/s)", "偏り (m/s)"],
                        [[k, str(b["steps"]), _f(b["mae"]), f"{b['bias']:+.2f}"] for k, b in c["by_reason"].items()]))

    for l in labels:
        D = res[l].get("D")
        if not D:
            continue
        L.append(f"\n#### {name}: D. 分布の診断（{l}）\n")
        L.append(f"- 譲れの場面: 手本の目標が 0.5 m/s 以下、理由が {' / '.join(GIVE)}、v > 1 m/s のステップ（{D['give_steps']} ステップ、"
                 f"{D['give_events']} 回、p[0] の平均 {_f(D['give_p0_mean'])}）。")
        L.append(f"- 空いた道: 手本の理由が cruise で目標が 5 m/s 以上のステップ（{D['free_steps']} ステップ）。\n")
        L.append(_table(["デコード", "譲れの場面で 0.5 m/s 以下になる割合", "空いた道で手本の 80 % を下回る割合", "空いた道での手本に対する比の平均"],
                        [[_decode_ja(k, D), _pct(d["give_stop_share"]), _pct(d["free_slow_share"], 2), _f(d["free_mean_ratio"], 3)]
                         for k, d in D["decodes"].items()]))
    return "\n".join(L) + "\n"


def _dig(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


# --------------------------------------------------------------------------------------------------------- figures
COLORS = ["#eb6834", "#2a78d6", "#00b894"]        # the repository's expert orange and model blue, then aqua
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def figures(name, labels, res, data, follow, outdir, title, names=None):
    """NAME_decel.png, NAME_stop.png, NAME_gap.png and, for the first run an agent drove, NAME_target.png.
    names: label -> the name written in the figures (matplotlib's own font has no Japanese)."""
    names = names or {l: l for l in labels}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                         "axes.spines.top": False, "axes.spines.right": False})
    labels = labels[:len(COLORS)]
    made = []

    # 1) how often the car brakes at least this hard, of the steps it moves
    fig, ax = plt.subplots(figsize=(8, 4.6))
    xs = np.linspace(0.3, 7.0, 135)
    for l, c in zip(labels, COLORS):
        a = np.concatenate([r["a"][(r["v"][:-1] > V_REST) | (r["v"][1:] > V_REST)] for r in data[l] if r["n"] > 2])
        ax.plot(xs, [100 * np.mean(-a >= x) for x in xs], color=c, linewidth=2, label=names[l])
    ax.set_yscale("log")
    ax.set_xlabel("deceleration (m/s²)"); ax.set_ylabel("share of moving steps braking at least this hard (%)")
    ax.set_title(f"How hard the car brakes ({title})", loc="left", color=INK, fontsize=12)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_xlim(0.3, 7.0)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(f"{outdir}/{name}_decel.png", dpi=150); plt.close(fig)
    made.append(f"{name}_decel.png")

    # 2) the last 4 s of the stops from more than 3 m/s: speed against the time to rest (median, 25-75 % band)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    tt = -np.arange(40, -1, -1) * DT
    for l, c in zip(labels, COLORS):
        by = {(r["town"], r["episode"]): r for r in data[l]}
        prof = [by[e["town"], e["episode"]]["v"][e["k"] - 40:e["k"] + 1] for e in res[l]["A"]["_stop_events"] if e["k"] >= 40]
        if len(prof) < 5:
            continue
        prof = np.array(prof) * 3.6
        ax.fill_between(tt, np.percentile(prof, 25, 0), np.percentile(prof, 75, 0), color=c, alpha=0.14, linewidth=0)
        ax.plot(tt, np.median(prof, 0), color=c, linewidth=2, label=f"{names[l]} ({len(prof)} stops)")
    ax.set_xlabel("time before the car stands (s)"); ax.set_ylabel("speed (km/h)")
    ax.set_title(f"The last 4 s of a stop: median and 25–75 % band ({title})", loc="left", color=INK, fontsize=12)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_xlim(-4, 0); ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(f"{outdir}/{name}_stop.png", dpi=150); plt.close(fig)
    made.append(f"{name}_stop.png")

    # 3) the gap kept behind the vehicle ahead, by speed (tools/follow_analyze.py's gap_by_speed)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    drawn = False
    for l, c in zip(labels, COLORS):
        try:
            x, m, lo, hi = follow_analyze.gap_by_speed(follow[l], np.arange(0, 11.5, 0.5))
        except ValueError:
            continue
        if not len(x):
            continue
        ax.fill_between(x * 3.6, lo, hi, color=c, alpha=0.12, linewidth=0)
        ax.plot(x * 3.6, m, color=c, linewidth=2, label=names[l])
        drawn = True
    if drawn:
        vv = np.linspace(0, 10.5, 50)
        ax.plot(vv * 3.6, follow_analyze.GAP0 + vv ** 2 / (2 * follow_analyze.B), color=INK2, linewidth=1, linestyle=(0, (4, 3)),
                label="expert rule: 4 m + v²/2b, b = 2.5 m/s²")
        ax.set_xlabel("ego speed (km/h)"); ax.set_ylabel("gap to the vehicle ahead (m)")
        ax.set_title(f"Gap behind the vehicle ahead: median and 25–75 % band ({title})", loc="left", color=INK, fontsize=12)
        ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_xlim(0, 44); ax.set_ylim(0, None)
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout(); fig.savefig(f"{outdir}/{name}_gap.png", dpi=150)
        made.append(f"{name}_gap.png")
    plt.close(fig)

    # 4) the minute of the first agent-driven run with the most spikes of the model's own target
    lm = next((l for l in labels if res[l]["C"]["model"]), None)
    if lm is not None:
        best = None
        for r in data[lm]:
            for i in range(0, max(r["n"] - 600, 1), 100):
                n = spikes(r["tr"][i:i + 600])
                if best is None or n > best[0]:
                    best = (n, r, i)
        n, r, i = best
        sl = slice(i, min(i + 600, r["n"]))
        fig, ax = plt.subplots(figsize=(10, 4.6))
        ax.plot(r["t"][sl], r["te"][sl] * 3.6, color=COLORS[0], linewidth=1.6, label="expert's target")
        ax.plot(r["t"][sl], r["tr"][sl] * 3.6, color=COLORS[1], linewidth=1.2, label=f"{names[lm]}'s target (before the safety layers)")
        ax.plot(r["t"][sl], r["v"][sl] * 3.6, color=INK, linewidth=2, label="ego speed")
        ax.set_xlabel("time (s)"); ax.set_ylabel("km/h")
        ax.set_title(f"Target speeds and speed, {names[lm]} driving: {r['town']} ep {r['episode']} ({n} swings of 1.5 m/s within 1 s)",
                     loc="left", color=INK, fontsize=12, pad=28)
        ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_ylim(0, None)
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9)
        fig.tight_layout(); fig.savefig(f"{outdir}/{name}_target.png", dpi=150); plt.close(fig)
        made.append(f"{name}_target.png")
    return made


# ------------------------------------------------------------------------------------------------------------ main
def report(dirs, labels):
    res, data, follow = {}, {}, {}
    for d, l in zip(dirs, labels):
        runs = load_dir(d)
        data[l] = runs
        B, follow[l] = following(runs)
        res[l] = {"dir": d, "routes": [f"{r['town']}:{r['episode']}" for r in runs], "R": outcome(runs),
                  "A": comfort(runs), "B": B, "C": versus_expert(runs)}
        if res[l]["C"]["model"]:
            res[l]["D"] = distribution(runs)
    return res, data, follow


def _plain(o):
    """The results without the event lists (keys that begin with _) and numpy types, for the JSON file."""
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="+", metavar="DIR", help="evaluate.py --long_log folders (the same routes in each)")
    ap.add_argument("--labels", nargs="+", default=None, help="one name per DIR (default: the folders' names)")
    ap.add_argument("--fig_labels", nargs="+", default=None,
                    help="the names in the figures, one per DIR (default: --labels; matplotlib's font has no Japanese)")
    ap.add_argument("--name", default="long", help="the output files' stem")
    ap.add_argument("--title", default=None, help="what the runs are, for the figures' titles (default: --name)")
    ap.add_argument("--out", default="docs/longitudinal")
    ap.add_argument("--doc", default=None, metavar="FILE",
                    help="put the tables into this document, between its marker lines for --name, instead of OUT/NAME.md")
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--figures_for", nargs="+", default=None, metavar="LABEL",
                    help="the runs drawn in the figures, at most three (default: the first three)")
    ap.add_argument("--compare", action="store_true",
                    help="a table of the main numbers first, one row per DIR, with the change against the first DIR")
    args = ap.parse_args()
    labels = args.labels or [os.path.basename(os.path.normpath(d)) for d in args.dirs]
    if len(labels) != len(args.dirs) or len(set(labels)) != len(labels):
        raise SystemExit("--labels: one name per DIR, all different")
    if args.fig_labels and len(args.fig_labels) != len(labels):
        raise SystemExit("--fig_labels: one name per DIR")
    if args.figures_for and (set(args.figures_for) - set(labels) or len(args.figures_for) > len(COLORS)):
        raise SystemExit(f"--figures_for: at most {len(COLORS)} of --labels")
    res, data, follow = report(args.dirs, labels)
    os.makedirs(args.out, exist_ok=True)
    md = markdown(args.name, labels, res, args.compare)
    if args.doc:
        into_doc(args.doc, args.name, md)
    else:
        with open(os.path.join(args.out, f"{args.name}.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(md)
    figs = []
    if not args.no_figures:
        try:
            figs = figures(args.name, args.figures_for or labels, res, data, follow, args.out, args.title or args.name,
                           dict(zip(labels, args.fig_labels or labels)))
        except ImportError:
            print("no matplotlib: the figures are left out (uv run --with matplotlib ...)", file=sys.stderr)
    with open(os.path.join(args.out, f"{args.name}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(_plain({"labels": labels, "figures": figs, "runs": res}), f, indent=1, ensure_ascii=False)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(md)


if __name__ == "__main__":
    main()
