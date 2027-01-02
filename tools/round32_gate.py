"""Round 32's decisions (docs/roadmap.md 2aa), the lines drawn before anything was collected. mc33p against mcavg3p, its
start. Each ends in "gate: ok ..." or "gate: stop ...".

scenes    before the collection: mcavg3p breaks the zebra rule in at least SCENES of the turn scenes (evaluate.py --suite
          turns, turns_bj). Fewer, and half as many could not be told apart: round32.sh adds turns2, turns2_bj; fewer still,
          the round ends before anything is collected
material  before the training: the model's own drives (collect.py --turn_end) hold at least MOMENTS moments of a moving car
          told to stop for people past a turn (collect.py people_kind), four times the 101 of round 26's own
          drives; the trials had 41 in 8,000 frames (363 scenes), so 120,000 should hold about 600
recipe    mc33p was trained on mc28p's sets, weights and settings but for its start, its name and the new sets, whose share is
          fixed (train.py --dir_share)
turns     mc33p drives the same turn scenes; a stop here ends the round before the long routes
          1. the turn scenes: those with a crosswalk violation at most RATIO of the base's, and the sign test of the scenes that
             changed below P
          2. not too careful: scenes that end stuck not clearly more (the same test), the mean time of the scenes both get
             through at most SLOWER longer; scenes with a collision or a red light not clearly more
keep      3. the 277 KeiSim routes of roadmap 2y: at least CLEAN completed without a violation, those with a collision or a
             red light not clearly more
          4. no main or watched number of round 27's rulers clearly worse (99 % interval of the difference above 0)
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parked_report import load, sign_p  # noqa: E402
from round27_gate import recipe, verdict  # noqa: E402
from ruler_report import MAIN, WATCH, diff, readings, show  # noqa: E402

SCENES, MOMENTS, RATIO, P, SLOWER, ROUTES, CLEAN = 25, 400, 0.6, 0.05, 0.05, 277, 230
OFF = {"red_rule": "line"}              # train.py's options since mc28p, off


def has(r, *types):
    return any(i["type"] in types for i in r["infractions"])


def broke(r):
    return has(r, "crosswalk")


def stuck(r):
    return r["status"] in ("blocked", "timeout")


def crashed(r):
    return str(r["status"]).startswith("collision") or has(r, "red_light")


def clean(r):
    return r["status"] == "success" and not r["infractions"]


def changed(base, new, f):
    """(base's, new's, only in base, only in new, sign test's p) of the routes f holds for."""
    if base.keys() != new.keys():
        raise SystemExit(f"not the same routes: {len(base)} and {len(new)}")
    b, n = ({k for k, r in x.items() if f(r)} for x in (base, new))
    return len(b), len(n), len(b - n), len(n - b), sign_p(len(b - n), len(n - b))


def text(c):
    return f"{c[0]} -> {c[1]}, only before {c[2]}, only now {c[3]}, p = {c[4]:.3f}"


def not_more(what, base, new, f):
    c = changed(base, new, f)
    return what, not (c[3] > c[2] and c[4] < P), text(c) + " (not clearly more)"


def enough(res, least=SCENES):
    n, met = sum(map(broke, res.values())), sum(r.get("people_s", 0) > 0 for r in res.values())
    return [("turn scenes", n >= least, f"{n} with a crosswalk violation of {len(res)} ({n / max(met, 1):.1%} of the {met} "
             f"with people to give way to); at least {least} needed")]


def material(folders, least=MOMENTS):
    tot = {}
    for d in folders:
        files = glob.glob(os.path.join(d, "stats_w*.json"))
        if not files:
            raise SystemExit(f"{d}: no stats_w*.json")
        for p in files:
            with open(p) as f:
                for k, v in json.load(f).items():
                    tot[k] = tot.get(k, 0) + v
    n = {t: tot[f"pp_stop_{t}_moments"] for t in ("left", "right")}
    return [("material", sum(n.values()) >= least, f"{sum(n.values())} moments told to stop while moving (left {n['left']}, right "
             f"{n['right']}) in {tot['turn_scenes']} turns, {tot['frames']} frames; at least {least} needed")]


def trained(base, new, shares):
    """What differs from mc28p's training and should not. shares: ["data/NAME=S", ...], the new sets."""
    bad = recipe({**OFF, **base}, new, ("out", "init", "data", "dir_share", "epochs"))
    sets = [s.rsplit("=", 1)[0] for s in shares]
    for k, want in (("data", base["data"] + sets), ("dir_share", list(shares)), ("epochs", 4)):
        if new.get(k) != want:
            bad[k] = want, new.get(k)
    return bad


def turns(b, n):
    """b, n: the base's and the new model's scenes (parked_report.load)."""
    v = changed(b, n, broke)
    both = [k for k in b if b[k]["status"] == n[k]["status"] == "success"]
    t = [sum(x[k]["time"] for k in both) / max(len(both), 1) for x in (b, n)]
    return [
        ("turn scenes", v[1] <= RATIO * v[0] and v[4] < P, f"with a crosswalk violation {text(v)}, of {len(b)} (at most "
         f"{RATIO * v[0]:.1f}, p < {P})"),
        not_more("turn scenes, stuck", b, n, stuck),
        ("turn scenes, time", bool(both) and t[1] <= (1 + SLOWER) * t[0], f"{t[0]:.1f} -> {t[1]:.1f} s over {len(both)} (at most "
         f"{(1 + SLOWER) * t[0]:.1f})"),
        not_more("turn scenes, collision or red light", b, n, crashed),
    ]


def keep(routes, numbers):
    """routes: (base, new) of the 277; numbers: (base, new) of round 27's rulers."""
    if len(routes[0]) != ROUTES:
        raise SystemExit(f"{len(routes[0])} routes, not {ROUTES}")
    c = changed(*routes, clean)
    worse = {k: d for k in MAIN + WATCH if k in numbers[0] and (d := diff(k, numbers[0][k], numbers[1][k]))["ci99"][0] > 0}
    return [
        ("routes", c[1] >= CLEAN, f"without a violation {text(c)}, of {len(routes[0])} (at least {CLEAN})"),
        not_more("routes, collision or red light", *routes, crashed),
        ("round 27's rulers", not worse, "none clearly worse" if not worse else "; ".join(
            f"{k} {show(k, d['base'])} -> {show(k, d['new'])} [99 %: {show(k, d['ci99'][0], True)}, {show(k, d['ci99'][1], True)}]"
            for k, d in worse.items())),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = {k: sub.add_parser(k) for k in ("scenes", "material", "recipe", "turns", "keep")}
    p["scenes"].add_argument("--res", nargs="+", required=True, help="evaluate.py's results of the turn suites")
    p["material"].add_argument("--sets", nargs="+", required=True)
    for k in ("base", "new"):
        p["recipe"].add_argument(f"--{k}", required=True)
        for w in ("turns", "keep"):
            p[w].add_argument(f"--{k}", nargs="+", required=True, help="evaluate.py's results, the same suites in the same order")
    p["recipe"].add_argument("--share", nargs="+", required=True, metavar="DIR=S")
    p["keep"].add_argument("--rulers", required=True, help="tools/ruler_report.py's directory")
    p["keep"].add_argument("--names", nargs=2, required=True, metavar=("BASE", "NEW"))
    for k in ("scenes", "material", "turns", "keep"):
        p[k].add_argument("--json", required=True)
    a = ap.parse_args()
    if a.what == "scenes":
        verdict(enough(load(a.res)), a.json)
    elif a.what == "material":
        verdict(material(a.sets), a.json)
    elif a.what == "recipe":
        import torch
        args = [torch.load(f, map_location="cpu", weights_only=False)["args"] for f in (a.base, a.new)]
        bad = trained(*args, a.share)
        for k, (b, n) in bad.items():
            print(f"{k}: {str(b)[:200]} -> {str(n)[:200]}")
        if bad:
            sys.exit(f"{a.new} was not trained as round 32 plans")
        print(f"{a.new}: trained like {a.base}, 4 epochs, with {' '.join(a.share)}")
    elif a.what == "turns":
        verdict(turns(load(a.base), load(a.new)), a.json)
    else:
        r = readings(a.rulers, a.names)
        verdict(keep((load(a.base), load(a.new)), [r[n]["numbers"] for n in a.names]), a.json)


if __name__ == "__main__":
    main()
