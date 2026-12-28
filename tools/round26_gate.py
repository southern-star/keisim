"""Round 26's gate (docs/roadmap.md 2s): mc27p against mc26p, all three or it stops.

1. KeiView's parked cars: at least --kv_more more of the 40 routes completed
2. people past a turn: missed while moving (tools/people_read_report.py, "moving both") at most --miss_ratio of the
   base's, and routes with a crosswalk violation at most --cw_max in the KeiSim zebra suites
3. nothing lost: at least --sim_need of the 40 KeiSim routes with parked cars completed

    python tools/round26_gate.py --kv_base A.json B.json --kv_new ... --sim_base ... --sim_new ... --cw_base ... \\
        --cw_new ... --people people_r26.json --names keipilot_mc26p keipilot_mc27p --json gate_r26.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parked_report import compare, load  # noqa: E402


def violations(res):
    """The routes with a crosswalk violation."""
    return sorted(k for k, r in res.items() if any(i["type"] == "crosswalk" for i in r.get("infractions", ())))


def hits(res):
    return sum(str(r["status"]).startswith("collision") for r in res.values())


def gate(kv, sim, cw, people, names, kv_more, miss_ratio, cw_max, sim_need):
    """kv, sim, cw: (base, new) of parked_report.load -> [(what, ok, text)]"""
    k, s = compare(*kv), compare(*sim)
    if cw[0].keys() != cw[1].keys():
        raise SystemExit("not the same zebra routes")
    v = [len(violations(r)) for r in cw]
    m = [people[n]["moving both"][0] for n in names]
    return [
        ("KeiView parked", k["new"] >= k["base"] + kv_more,
         f"{k['base']} -> {k['new']} of {k['routes']} completed (+{kv_more} needed), better {len(k['better'])}, worse "
         f"{len(k['worse'])}, p = {k['p']:.3f}; collisions {hits(kv[0])} -> {hits(kv[1])}"),
        ("people read", m[1] <= miss_ratio * m[0],
         f"missed while moving {m[0]:.1%} -> {m[1]:.1%} (at most {miss_ratio * m[0]:.1%})"),
        ("zebra suites", v[1] <= cw_max, f"routes with a violation {v[0]} -> {v[1]} of {len(cw[0])} (at most {cw_max})"),
        ("KeiSim parked", s["new"] >= sim_need,
         f"{s['base']} -> {s['new']} of {s['routes']} completed ({sim_need} needed); collisions {hits(sim[0])} -> {hits(sim[1])}"),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for s in ("kv", "sim", "cw"):
        for w in ("base", "new"):
            ap.add_argument(f"--{s}_{w}", nargs="+", required=True, help="evaluate.py results, the same suites in the same order")
    ap.add_argument("--people", required=True, help="people_read_report.py --json")
    ap.add_argument("--names", nargs=2, required=True, metavar=("BASE", "NEW"), help="the two in --people")
    ap.add_argument("--kv_more", type=int, default=7)
    ap.add_argument("--miss_ratio", type=float, default=0.6)
    ap.add_argument("--cw_max", type=int, default=8)
    ap.add_argument("--sim_need", type=int, default=30)
    ap.add_argument("--json")
    a = ap.parse_args()
    with open(a.people) as f:
        people = json.load(f)
    rows = gate(*((load(getattr(a, f"{s}_base")), load(getattr(a, f"{s}_new"))) for s in ("kv", "sim", "cw")), people,
                a.names, a.kv_more, a.miss_ratio, a.cw_max, a.sim_need)
    for what, ok, text in rows:
        print(f"{'ok  ' if ok else 'STOP'} {what}: {text}")
    word = "ok" if all(ok for _, ok, _ in rows) else "stop"
    print(f"gate: {word} ({sum(ok for _, ok, _ in rows)} of {len(rows)} met)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"gate": word, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
