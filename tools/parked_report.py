"""Two models on the same parked-car routes (evaluate.py --suite parked), side by side: how each ended, which routes
changed, and whether the new one completes enough of them (round 25's gate, docs/roadmap.md 2r).

    python tools/parked_report.py --base mc22p_parked.json mc22p_parked_600m.json \
        --new mc26p_parked.json mc26p_parked_600m.json --need 33 --json gate.json
"""
import argparse
import json
from math import comb


def load(files):
    """{(file's place in the list, town, episode): the route's result}"""
    out = {}
    for i, f in enumerate(files):
        with open(f) as h:
            for r in json.load(h)["results"]:
                out[i, r["town"], r["episode"]] = r
    return out


def sign_p(better, worse):
    """Two-sided sign test of the routes that changed."""
    n, k = better + worse, max(better, worse)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0


def compare(base, new):
    if base.keys() != new.keys():
        raise SystemExit(f"not the same routes: {len(base)} and {len(new)}, {len(base.keys() ^ new.keys())} in one only")
    def ok(r):
        return r["status"] == "success"
    better = sorted(k for k in base if ok(new[k]) and not ok(base[k]))
    worse = sorted(k for k in base if ok(base[k]) and not ok(new[k]))
    return {"routes": len(base), "base": sum(map(ok, base.values())), "new": sum(map(ok, new.values())),
            "better": better, "worse": worse, "p": sign_p(len(better), len(worse))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--new", nargs="+", required=True, help="the same suites in the same order")
    ap.add_argument("--need", type=int, default=0, help="routes the new model must complete (all files together)")
    ap.add_argument("--json")
    a = ap.parse_args()
    if len(a.base) != len(a.new):
        ap.error("--base and --new: the same suites in the same order")
    base, new = load(a.base), load(a.new)
    r = compare(base, new)
    for name, d in (("base", base), ("new", new)):
        ends = [x["status"] for x in d.values()]
        print(f"{name}: {r[name]} of {r['routes']} completed; " +
              ", ".join(f"{s} {ends.count(s)}" for s in sorted(set(ends)) if s != "success"))
    for what in ("better", "worse"):
        print(f"{what}: {len(r[what])}")
        for k in r[what]:
            print(f"  {a.new[k[0]].rsplit('/', 1)[-1]} {k[1]}/{k[2]}: {base[k]['status']} -> {new[k]['status']}")
    print(f"sign test of the routes that changed: p = {r['p']:.3f}")
    r["gate"] = "ok" if r["new"] >= a.need else "stop"
    print(f"gate: {r['gate']} ({r['new']} completed, {a.need} needed)")
    if a.json:
        with open(a.json, "w") as h:
            json.dump(r, h)


if __name__ == "__main__":
    main()
