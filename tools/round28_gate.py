"""Round 28's decisions (docs/roadmap.md 2u), the lines drawn before anything was collected. Each ends in "gate: ok ..." or
"gate: stop ...".

follows  does the ruler (tools/parked_wait_report.py "after") follow the driving? mc28p misses a third less there than
         mc27p. ok: fewer of its 40 KeiView routes with parked cars end with the two sides waiting for each other for
         good than mc27p's, and the ruler counts. stop: the ruler is only for the record
gate     mc29p against mc27p, all of them:
         1. the ruler, if it counts: misses at most RATIO of the base's, the 95 % interval of the difference below 0
         2. KeiView's 40 routes with parked cars: at least KV_NEED completed, at most WAIT_MAX waiting for good
         3. nothing lost: KeiSim's 40 routes with parked cars, SIM_NEED completed; the 60 zebra routes, at most CW_MAX
            with a violation; no main or watched number of round 27's rulers clearly worse (99 % interval above 0)
         Round 30 (2v) keeps these lines and adds two, where mc28p was weak:
         4. --go_as MODEL: standing and told to go, missed no more often than MODEL (the ruler's "go" moments)
         5. --ped_max N: at most N zebra routes with a person hit

A route "waits for good" when it ends blocked (or out of time) and the expert would have waited there too (evaluate.py
blocked_cause "traffic"): mc27p's seven of round 26.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parked_report import compare, load  # noqa: E402
from round26_gate import hits, violations  # noqa: E402
from round27_gate import verdict  # noqa: E402
from ruler_report import MAIN, WATCH, diff, readings, show  # noqa: E402

RATIO, KV_NEED, WAIT_MAX, SIM_NEED, CW_MAX = 0.6, 32, 3, 31, 12


def waiting(res):
    """The routes that end with both sides waiting for good."""
    return sorted(k for k, r in res.items() if r["status"] in ("blocked", "timeout")
                  and r.get("blocked_by", {}).get("cause") == "traffic")


def follows(base, new):
    if base.keys() != new.keys():
        raise SystemExit("not the same KeiView routes")
    b, n = len(waiting(base)), len(waiting(new))
    c = compare(base, new)
    return [("waiting for good", n < b, f"{b} -> {n} of {len(base)} KeiView routes (fewer needed for the ruler to count); "
             f"completed {c['base']} -> {c['new']}")]


def ruler(base, new, ratio=RATIO):
    d = diff("wait after", base, new)
    return ("ruler", d["new"] <= ratio * d["base"] and d["ci95"][1] < 0,
            f"missed right after the car ahead {100 * d['base']:.1f} -> {100 * d['new']:.1f} % (at most {100 * ratio * d['base']:.1f}), "
            f"{100 * d['diff']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}] over {len(base)} moments")


def go(base, new, limit):
    """Rows of the "go" moments: the base's, the new model's and those of the model it must not be worse than."""
    d, most = diff("wait go", base, new), diff("wait go", base, limit)["new"]
    return ("go", d["new"] <= most, f"standing and told to go, missed {100 * d['base']:.1f} -> {100 * d['new']:.1f} % (at most "
            f"{100 * most:.1f}), {100 * d['diff']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}] over {len(base)} moments")


def people(base, new, most):
    b, n = (sum(any(i["type"] == "pedestrian" for i in r["infractions"]) for r in x.values()) for x in (base, new))
    return ("people hit", n <= most, f"{b} -> {n} of {len(new)} zebra routes (at most {most})")


def gate(kv, sim, cw, numbers, wait=None):
    """kv, sim, cw: (base, new) of parked_report.load; numbers: (base, new) of round 27's rulers; wait: (base, new) rows of
    the "after" moments, None: only for the record -> [(what, ok, text)]"""
    k, s = compare(*kv), compare(*sim)
    if cw[0].keys() != cw[1].keys():
        raise SystemExit("not the same zebra routes")
    v, w = ([len(f(r)) for r in p] for f, p in ((violations, cw), (waiting, kv)))
    worse = {n: d for n in MAIN + WATCH if n in numbers[0] and (d := diff(n, numbers[0][n], numbers[1][n]))["ci99"][0] > 0}
    return ([ruler(*wait)] if wait else []) + [
        ("KeiView parked", k["new"] >= KV_NEED,
         f"{k['base']} -> {k['new']} of {k['routes']} completed ({KV_NEED} needed), better {len(k['better'])}, worse "
         f"{len(k['worse'])}, p = {k['p']:.3f}; collisions {hits(kv[0])} -> {hits(kv[1])}"),
        ("KeiView waiting for good", w[1] <= WAIT_MAX, f"{w[0]} -> {w[1]} routes (at most {WAIT_MAX})"),
        ("KeiSim parked", s["new"] >= SIM_NEED,
         f"{s['base']} -> {s['new']} of {s['routes']} completed ({SIM_NEED} needed); collisions {hits(sim[0])} -> {hits(sim[1])}"),
        ("zebra suites", v[1] <= CW_MAX, f"routes with a violation {v[0]} -> {v[1]} of {len(cw[0])} (at most {CW_MAX})"),
        ("round 27's rulers", not worse, "none clearly worse" if not worse else "; ".join(
            f"{n} {show(n, d['base'])} -> {show(n, d['new'])} [99 %: {show(n, d['ci99'][0], True)}, {show(n, d['ci99'][1], True)}]"
            for n, d in worse.items())),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("follows")
    p.add_argument("--not_yet", required=True, help="a file of the new model's that must not be there yet")
    q = sub.add_parser("gate")
    for x in (p, q):
        x.add_argument("--kv_base", nargs="+", required=True, help="evaluate.py results, the same suites in the same order")
        x.add_argument("--kv_new", nargs="+", required=True)
        x.add_argument("--json", required=True)
    for s in ("sim", "cw"):
        for w in ("base", "new"):
            q.add_argument(f"--{s}_{w}", nargs="+", required=True)
    q.add_argument("--dir", required=True, help="ruler_report.py read's folder")
    q.add_argument("--wait", required=True, help="parked_wait_report.py read's file")
    q.add_argument("--follows", required=True, help="the file of `follows`")
    q.add_argument("--go_as", default=None, metavar="MODEL", help="round 30: miss no more \"go\" moments than MODEL in --wait")
    q.add_argument("--ped_max", type=int, default=None, help="round 30: at most this many zebra routes with a person hit")
    q.add_argument("--names", nargs=2, required=True, metavar=("BASE", "NEW"))
    a = ap.parse_args()
    if a.what == "follows":
        if os.path.exists(a.not_yet):
            sys.exit(f"decided too late: {a.not_yet} is there")
        verdict(follows(load(a.kv_base), load(a.kv_new)), a.json)
        return
    with open(a.follows) as f:
        counts = json.load(f)["gate"] == "ok"
    with open(a.wait) as f:
        w = json.load(f)["models"]
    wait = [w[n]["after"] for n in a.names]
    if not counts:
        print("for the record, " + ruler(*wait)[2])
    r = readings(a.dir, a.names)
    rows = gate(*((load(getattr(a, f"{s}_base")), load(getattr(a, f"{s}_new"))) for s in ("kv", "sim", "cw")),
                [r[n]["numbers"] for n in a.names], wait if counts else None)
    if a.go_as is not None:
        rows.append(go(*(w[n]["go"] for n in (*a.names, a.go_as))))
    if a.ped_max is not None:
        rows.append(people(load(a.cw_base), load(a.cw_new), a.ped_max))
    verdict(rows, a.json, ruler_counts=counts)


if __name__ == "__main__":
    main()
