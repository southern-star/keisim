"""Round 27's decisions (docs/roadmap.md 2t): does training five times as long help? The lines were drawn before mc28p
was read. Each step ends in "gate: ok ..." or "gate: stop ...".

select  which of the seven main numbers count, from models whose driving is known, BEFORE mc28p is read. The people
        and parked numbers count only if mc22p and mc26p differ the way their drives did (DROVE) and the 95 % interval
        of the difference leaves 0 out; the others are only watched. Give-way and lights count as they are: no two
        models are known to drive differently there.
ruler   1. the mean of the numbers that count is at most RATIO of the base's, the 95 % interval of the difference below 0
        2. that difference is more than NOISE times the one between two trainings that differ in the random seed only
        3. no main or watched number clearly worse (the 99 % interval of its difference above 0)
drive   the KeiSim routes: neither the completions nor the routes with an infraction clearly worse (two-sided sign test
        of the routes that changed, p < 0.05)
recipe  a training used the base's settings, sets and weights, but for --differ

    python tools/round27_gate.py select --dir runs/twopc/ruler_r27 --a keipilot_mc22p --b keipilot_mc26p \\
        --not_yet keipilot_mc28p keipilot_mc27ps1 --json runs/twopc/use_r27.json
    python tools/round27_gate.py ruler --dir runs/twopc/ruler_r27 --use runs/twopc/use_r27.json --base keipilot_mc27p \\
        --new keipilot_mc28p --noise keipilot_mc27ps1 --json runs/twopc/gate_r27.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ruler_report import MAIN, WATCH, average, diff, readings, show  # noqa: E402

RATIO, NOISE = 0.85, 2.0
# How mc26p's full evaluation differs from mc22p's (roadmap 2r): +1 worse, -1 better, 0 no difference to go by.
# People: routes with a crosswalk violation 19 -> 33 of 867 in KeiSim, 7 -> 5 of 287 in KeiView. Parked cars: routes
# completed 26 -> 33 of 40 in KeiSim, 4 -> 9 of 20 in KeiView.
DROVE = {"people sim moving": 1, "people kv moving": 0, "parked sim go": -1, "parked kv go": -1}


def select(a, b):
    """{number: (counts, text)} for the main numbers; a, b: {number: rows} of the two models."""
    out = {}
    for k in MAIN:
        if k not in DROVE:
            out[k] = True, "counts (no two models known to differ)"
            continue
        d = diff(k, a[k], b[k])
        lo, hi = d["ci95"]
        text = f"{show(k, d['base'])} -> {show(k, d['new'])}, {show(k, d['diff'], True)} [{show(k, lo, True)}, {show(k, hi, True)}]"
        want = DROVE[k]
        ok = (want > 0 and lo > 0) or (want < 0 and hi < 0)
        drove = {1: "drove worse", -1: "drove better", 0: "drove alike"}[want]
        out[k] = ok, f"{'counts' if ok else 'watched only'} ({drove}; {text})"
    return out


def ruler(use, base, new, noise, ratio=RATIO, times=NOISE):
    """[(what, ok, text)]; use: the numbers that count; base, new, noise: {number: rows}."""
    m, z = average(use, base, new), average(use, base, noise)
    worse = {k: d for k in MAIN + WATCH if k in base and (d := diff(k, base[k], new[k]))["ci99"][0] > 0}
    return [
        ("mean", m["ratio"] <= ratio and m["ci95"][1] < 0,
         f"{100 * m['base']:.1f} -> {100 * m['new']:.1f} %, x{m['ratio']:.2f} (at most x{ratio:g}), "
         f"{100 * m['diff']:+.1f} [{100 * m['ci95'][0]:+.1f}, {100 * m['ci95'][1]:+.1f}] over {len(use)} numbers"),
        ("noise", m["diff"] < 0 and abs(m["diff"]) > times * abs(z["diff"]),
         f"{100 * m['diff']:+.1f} against {100 * z['diff']:+.1f} by the seed alone (more than {times:g} times needed)"),
        ("nothing worse", not worse, "none" if not worse else "; ".join(
            f"{k} {show(k, d['base'])} -> {show(k, d['new'])} [99 %: {show(k, d['ci99'][0], True)}, {show(k, d['ci99'][1], True)}]"
            for k, d in worse.items())),
    ]


def drive(base, new):
    """The same for two results of parked_report.load, and the routes that changed."""
    from parked_report import compare, sign_p
    c = compare(base, new)

    def bad(r):
        return bool(r["infractions"])
    better = sorted(k for k in base if bad(base[k]) and not bad(new[k]))
    worse = sorted(k for k in base if bad(new[k]) and not bad(base[k]))
    p = sign_p(len(better), len(worse))
    rows = [("completed", not (len(c["worse"]) > len(c["better"]) and c["p"] < 0.05),
             f"{c['base']} -> {c['new']} of {c['routes']}, better {len(c['better'])}, worse {len(c['worse'])}, p = {c['p']:.3f}"),
            ("infractions", not (len(worse) > len(better) and p < 0.05),
             f"routes with one {sum(map(bad, base.values()))} -> {sum(map(bad, new.values()))}, better {len(better)}, "
             f"worse {len(worse)}, p = {p:.3f}")]
    changed = {k: [f"{r[k]['status']}" + "".join(f" {i['type']}" for i in r[k]["infractions"]) for r in (base, new)]
               for k in sorted({*c["better"], *c["worse"], *better, *worse})}
    return rows, changed


def recipe(base, new, differ):
    """The settings that differ and should not: {name: (base's, new's)}."""
    return {k: (base.get(k), new.get(k)) for k in sorted(base.keys() | new.keys())
            if k not in differ and base.get(k) != new.get(k)}


def verdict(rows, path=None, **more):
    for what, ok, text in rows:
        print(f"{'ok  ' if ok else 'STOP'} {what}: {text}")
    word = "ok" if all(ok for _, ok, _ in rows) else "stop"
    if path:
        with open(path, "w") as f:
            json.dump({"gate": word, "rows": rows, **more}, f, indent=1)
    print(f"gate: {word} ({sum(bool(ok) for _, ok, _ in rows)} of {len(rows)} met)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("select")
    p.add_argument("--dir", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--not_yet", nargs="+", required=True, help="models that must not have been read")
    p.add_argument("--json", required=True)
    p = sub.add_parser("ruler")
    p.add_argument("--dir", required=True)
    p.add_argument("--use", required=True, help="select's file")
    for k in ("base", "new", "noise"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--json", required=True)
    p = sub.add_parser("drive")
    p.add_argument("--base", nargs="+", required=True)
    p.add_argument("--new", nargs="+", required=True, help="the same suites in the same order")
    p.add_argument("--json", required=True)
    p = sub.add_parser("recipe")
    p.add_argument("--base", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--differ", nargs="+", required=True)
    a = ap.parse_args()
    if a.what == "select":
        early = [m for m in a.not_yet if os.path.exists(os.path.join(a.dir, m + ".json"))]
        if early:
            sys.exit(f"read before the numbers were chosen: {' '.join(early)}")
        r = readings(a.dir, [a.a, a.b])
        s = select(r[a.a]["numbers"], r[a.b]["numbers"])
        for k, (_, text) in s.items():
            print(f"{k}: {text}")
        with open(a.json, "w") as f:
            json.dump({"sets": r[a.a]["sets"], "use": [k for k, (ok, _) in s.items() if ok], "why": s}, f, indent=1)
    elif a.what == "ruler":
        with open(a.use) as f:
            u = json.load(f)
        r = readings(a.dir, [a.base, a.new, a.noise])
        if r[a.base]["sets"] != u["sets"]:
            sys.exit("the numbers were chosen on other sets")
        print("counts: " + ", ".join(u["use"]))
        verdict(ruler(u["use"], *(r[m]["numbers"] for m in (a.base, a.new, a.noise))), a.json, use=u["use"])
    elif a.what == "drive":
        from parked_report import load
        if len(a.base) != len(a.new):
            ap.error("--base and --new: the same suites in the same order")
        rows, changed = drive(load(a.base), load(a.new))
        for (i, town, ep), (b, n) in changed.items():
            print(f"  {os.path.basename(a.new[i])} {town}/{ep}: {b} -> {n}")
        verdict(rows, a.json)
    else:
        import torch
        args = [torch.load(f, map_location="cpu", weights_only=False)["args"] for f in (a.base, a.new)]
        bad = recipe(*args, a.differ)
        for k, (b, n) in bad.items():
            print(f"{k}: {str(b)[:200]} -> {str(n)[:200]}")
        if bad:
            sys.exit(f"{a.new} was not trained like {a.base}")
        print(f"{a.new}: trained like {a.base} but for " + ", ".join(f"{k} {args[1].get(k)}" for k in a.differ))


if __name__ == "__main__":
    main()
