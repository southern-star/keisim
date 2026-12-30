"""Round 29's decisions (docs/roadmap.md 2w), the lines drawn before anything was collected. mc30p against mc22p, in this
order; the round ends at the first "gate: stop ...".

pictures  A. can it read the training town's pictures? On data/ho_training_town (tools/next_read_report.py)
          1. within 15 m of the stop line, red and green each read right in at least NEAR of the frames
          2. the error of the target speed at most half of the base's
          3. where there is no light, one is read no more often than by the base
          4. red read as green in at most RED_GREEN of the red frames
keep      B. has it forgotten nothing? No main or watched number of round 27's rulers clearly worse (99 % interval above 0)
towns     C. does it drive? The real towns (web/next/tools/gaps.mjs, 14 cases x 3 drives) and the training town
          (tools/training.mjs, 4 quarters x 4 towns)
          1. its cameras get the screen's picture: standing without a reason (mean of the cases) at most half of the base's,
             faster, no more red lights passed, no more contacts
          2. the pictures as they are now: at least KMH, no more red lights passed, no more contacts
          3. the training town: at least DONE of 16 driven through, no red light passed, no contact
routes    D. KeiSim's 60 zebra routes and 40 with parked cars: not clearly worse (sign test of the routes that changed, p < 0.05)
mend      puts drives made again (--again) in the place of those that failed in --file; prints the places that still fail
recipe    mc30p was trained like mc22p but for its start, its name, and the new set with its share
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from next_read_report import GREEN, NONE, RED, pct, rate  # noqa: E402
from parked_report import compare, load, sign_p  # noqa: E402
from round26_gate import hits, violations  # noqa: E402
from round27_gate import recipe, verdict  # noqa: E402
from ruler_report import MAIN, WATCH, diff, readings, show  # noqa: E402

NEAR, HALF, RED_GREEN, KMH, DONE = 0.9, 0.5, 0.01, 21.0, 12
CASES, RUNS, QUARTERS, SEEDS = 14, 3, 4, 4


def pictures(base, new):
    out = []
    for c, name in ((RED, "red"), (GREEN, "green")):
        b, n = (rate(r["near"]["0-15"], c, c) for r in (base, new))
        out.append((f"{name} within 15 m", n[1] > 0 and n[0] >= NEAR * n[1], f"read right {pct(*b)} -> {pct(*n)} (at least {NEAR:.0%})"))
    b, n = base["all"]["speed"], new["all"]["speed"]
    out.append(("target speed", n <= HALF * b, f"error {b:.2f} -> {n:.2f} m/s (at most {HALF * b:.2f})"))
    (wb, ob), (wn, on) = ((sum(t[NONE]) - t[NONE][NONE], sum(t[NONE])) for t in (r["all"]["lights"] for r in (base, new)))
    out.append(("no light", wn <= wb, f"one read all the same {pct(wb, ob)} -> {pct(wn, on)} (no more)"))
    b, n = (rate(r["all"]["lights"], RED, GREEN) for r in (base, new))
    return out + [("red read green", n[0] <= RED_GREEN * n[1], f"{pct(*b)} -> {pct(*n)} (at most {RED_GREEN:.0%})")]


def keep(base, new):
    """base, new: {number: rows} of round 27's rulers."""
    worse = {n: d for n in MAIN + WATCH if n in base and (d := diff(n, base[n], new[n]))["ci99"][0] > 0}
    return [("round 27's rulers", not worse, "none clearly worse" if not worse else "; ".join(
        f"{n} {show(n, d['base'])} -> {show(n, d['new'])} [99 %: {show(n, d['ci99'][0], True)}, {show(n, d['ci99'][1], True)}]"
        for n, d in worse.items()))]


def key(j):
    """What tells one drive from another (gaps.mjs, training.mjs)."""
    return tuple(j[k] for k in (("quarter", "seed", "same") if "quarter" in j else ("place", "q", "same", "run")))


def whole(drives, n):
    bad = [key(j) for j in drives if j["r"].get("failed") is not None]
    if bad or len({key(j) for j in drives}) != n or len(drives) != n:
        raise SystemExit(f"{len(drives)} drives, {n} needed; failed: {bad}")
    return drives


def world(drives, same):
    """The 14 cases: each case's drives together, then the plain mean of the cases; contacts and red lights in all."""
    of = {}
    for j in drives:
        if j["same"] == same:
            of.setdefault((j["place"], j["q"]), []).append(j["r"])
    if len(of) != CASES:
        raise SystemExit(f"{len(of)} of {CASES} cases")
    mean = lambda f: sum(map(f, of.values())) / len(of)  # noqa: E731
    return {"stand": 100 * mean(lambda R: sum(r["stand"] for r in R) / sum(r["sec"] for r in R)),
            "kmh": mean(lambda R: sum(r["kmh"] for r in R) / len(R)),
            **{k: sum(r[k] for R in of.values() for r in R) for k in ("red", "hits", "again")}}


def towns(base, new, town_base, town_new):
    base, new = (whole(d, 2 * CASES * RUNS) for d in (base, new))
    town_base, town_new = (whole([j for j in d if j["same"] == "all"], QUARTERS * SEEDS) for d in (town_base, town_new))
    (b, n), (hb, hn) = ([world(d, s) for d in (base, new)] for s in ("all", ""))
    safe = lambda x, y: (y["red"] <= x["red"] and y["hits"] <= x["hits"],  # noqa: E731
                         f"red lights passed {x['red']} -> {y['red']}, contacts {x['hits']} -> {y['hits']} (no more)")
    t = [{"done": sum(j["r"]["done"] == 1 for j in d), **{k: sum(j["r"][k] for j in d) for k in ("red", "hits")}} for d in (town_base, town_new)]
    return [("same picture: standing", n["stand"] <= HALF * b["stand"],
             f"without a reason {b['stand']:.1f} -> {n['stand']:.1f} % (at most {HALF * b['stand']:.1f}); begun anew {b['again']} -> {n['again']}"),
            ("same picture: speed", n["kmh"] > b["kmh"], f"{b['kmh']:.1f} -> {n['kmh']:.1f} km/h (faster)"),
            ("same picture: safe", *safe(b, n)),
            ("as now: speed", hn["kmh"] >= KMH, f"{hb['kmh']:.1f} -> {hn['kmh']:.1f} km/h (at least {KMH:.0f})"),
            ("as now: safe", *safe(hb, hn)),
            ("training town", t[1]["done"] >= DONE and not t[1]["red"] and not t[1]["hits"],
             f"driven through {t[0]['done']} -> {t[1]['done']} of {QUARTERS * SEEDS} (at least {DONE}); red lights passed "
             f"{t[0]['red']} -> {t[1]['red']}, contacts {t[0]['hits']} -> {t[1]['hits']} (none)")]


def routes(cw, parked):
    if cw[0].keys() != cw[1].keys():
        raise SystemExit("not the same zebra routes")
    vb, vn = (set(violations(r)) for r in cw)
    c = compare(*parked)
    row = lambda what, better, worse, text: (what, not (worse > better and sign_p(better, worse) < 0.05),  # noqa: E731
                                             f"{text}, better {better}, worse {worse}, p = {sign_p(better, worse):.3f}")
    return [row("zebra suites", len(vb - vn), len(vn - vb), f"routes with a violation {len(vb)} -> {len(vn)} of {len(cw[0])}"),
            row("KeiSim parked", len(c["better"]), len(c["worse"]),
                f"{c['base']} -> {c['new']} of {c['routes']} completed; collisions {hits(parked[0])} -> {hits(parked[1])}")]


def mend(drives, again):
    """The failed drives replaced by the same ones made again; the places (or quarters) that still fail."""
    new = {key(j): j for j in again if j["r"].get("failed") is None}
    out = [new.get(key(j), j) if j["r"].get("failed") is not None else j for j in drives]
    return out, sorted({key(j)[0] for j in out if j["r"].get("failed") is not None})


OFF = {"give_soon": 0.0, "give_stop_share": 0.0, "give_stop_window": 1.5}        # train.py's options since mc22p, off


def trained(base, new, folder, share):
    """What differs from mc22p's training and should not."""
    bad = recipe({**OFF, **base}, new, ("out", "init", "data", "dir_share"))
    if new["data"] != base["data"] + [folder]:
        bad["data"] = len(base["data"]), len(new["data"])
    if new.get("dir_share") != [f"{folder}={share:g}"]:
        bad["dir_share"] = f"{folder}={share:g}", new.get("dir_share")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = {k: sub.add_parser(k) for k in ("pictures", "keep", "towns", "routes", "mend", "recipe")}
    for k in ("pictures", "keep"):
        p[k].add_argument("--dir", required=True)
        p[k].add_argument("--names", nargs=2, required=True, metavar=("BASE", "NEW"))
    for k in ("base", "new", "town_base", "town_new"):
        p["towns"].add_argument(f"--{k}", required=True)
    for k in ("cw", "parked"):
        for w in ("base", "new"):
            p["routes"].add_argument(f"--{k}_{w}", nargs="+", required=True)
    for k in ("pictures", "keep", "towns", "routes"):
        p[k].add_argument("--json", required=True)
    p["mend"].add_argument("--file", required=True)
    p["mend"].add_argument("--again")
    for k in ("base", "new", "folder"):
        p["recipe"].add_argument(f"--{k}", required=True)
    p["recipe"].add_argument("--share", type=float, required=True)
    a = ap.parse_args()

    def js(f):
        with open(f) as h:
            return json.load(h)
    if a.what in ("pictures", "keep"):
        r = readings(a.dir, a.names)
        verdict((pictures(*r.values()) if a.what == "pictures" else keep(*(x["numbers"] for x in r.values()))), a.json)
    elif a.what == "towns":
        verdict(towns(*map(js, (a.base, a.new, a.town_base, a.town_new))), a.json)
    elif a.what == "routes":
        verdict(routes(*((load(getattr(a, f"{k}_base")), load(getattr(a, f"{k}_new"))) for k in ("cw", "parked"))), a.json)
    elif a.what == "mend":
        out, bad = mend(js(a.file), js(a.again) if a.again else [])
        with open(a.file + ".tmp", "w") as h:
            json.dump(out, h, indent=1)
        os.replace(a.file + ".tmp", a.file)
        print(" ".join(bad))
    else:
        import torch
        bad = trained(*(torch.load(f, map_location="cpu", weights_only=False)["args"] for f in (a.base, a.new)), a.folder, a.share)
        for k, (b, n) in bad.items():
            print(f"{k}: {str(b)[:200]} -> {str(n)[:200]}")
        if bad:
            sys.exit(f"{a.new} was not trained like {a.base}")
        print(f"{a.new}: trained like {a.base}, with {a.folder} as {a.share:.0%} of the samples")


if __name__ == "__main__":
    main()
