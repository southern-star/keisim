"""Round 31's decisions (docs/red_stop_round.md), the lines drawn before the training. mc32p against mc30p (its start) and
mc22p (v0.15.0), in this order; the round ends at the first "gate: stop ...".

stop      A. does it stop at red? web/next/tools/stop.mjs, one car alone before every light of the six real towns (at most 24
          lanes each), its cameras with the screen's picture and as they are now, both together
          1. red all the way: over the line in at most HELD of the approaches
          2. amber on the way: over the line not clearly more often than mc30p (sign test of the lanes that changed, p < 0.05:
             mc30p measured twice differs from itself in about 17 of 230)
          3. it does not stop too soon: standing more than SOON m before the line in at most SHORT of the approaches (1 and 2)
          4. green all the way: driven through not clearly less often than by mc30p (the same test)
keep      B. does it read, and has it forgotten nothing?
          1. data/ho_training_town: round 29's lines (red and green within 15 m, no light where there is none)
          2. red read as green no more often than by mc30p (round 29's line was 1 %)
          3. no main or watched number of round 27's rulers clearly worse than mc22p's
towns     C. does it drive? Round 29's 84 drives in the real towns, and 16 in the training town
             (mc22p and mc30p driven again there: its parked cars had been missing)
          1. red lights passed: with the screen's picture fewer than mc30p, as now none
          2. contacts: none
          3. standing without a reason with the screen's picture at most half of mc22p's; as now at least 21 km/h
          4. the training town: at least 12 of 16 driven through, no red light passed, no contact
routes    D. KeiSim's 60 zebra routes and 40 with parked cars against mc22p, as round 29
recipe    mc32p was trained like mc30p but for its start, its name, the red rule and the training town's share
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round29_gate as r29  # noqa: E402
from next_read_report import GREEN, RED, pct, rate  # noqa: E402
from parked_report import load, sign_p  # noqa: E402
from round27_gate import recipe, verdict  # noqa: E402
from ruler_report import readings  # noqa: E402

HELD, SHORT, SOON = 0.05, 0.02, 8.0
REAL = ("shibuya", "ginza", "marunouchi", "roppongi", "asakusa", "bypass")
OFF = {"red_rule": "line"}              # train.py's options since mc30p, off


def approaches(drives):
    """{kind: the approaches in the real towns that count}; all towns with both pictures, or the round ends here."""
    lanes = {(o["place"], o["same"], o["kind"], o["lane"]) for o in drives}
    if len(lanes) != len(drives):
        raise SystemExit("approaches twice in one file")
    out = {k: [o for o in drives if o["kind"] == k and o["place"] in REAL and o["end"] != "left"] for k in ("held", "late", "green")}
    for k, O in out.items():
        if {(o["place"], o["same"]) for o in O} != {(p, s) for p in REAL for s in ("all", "now")}:
            raise SystemExit(f"{k}: not every town with both pictures")
    return out


def changed(base, new, kind):
    """(lanes only the base went over, lanes only the new one did), of those that count in both."""
    b, n = ({(o["place"], o["same"], o["lane"]): o["end"] == "passed" for o in r[kind]} for r in (base, new))
    both = b.keys() & n.keys()
    return sum(b[k] and not n[k] for k in both), sum(n[k] and not b[k] for k in both)


def stop(base, new):
    if {(o["place"], o["same"], o["kind"], o["lane"]) for o in base} != {(o["place"], o["same"], o["kind"], o["lane"]) for o in new}:
        raise SystemExit("not the same approaches")
    b, n = approaches(base), approaches(new)
    over = lambda O: (sum(o["end"] == "passed" for o in O), len(O))  # noqa: E731
    soon = lambda r: (sum(o["end"] == "stood" and o["d"] > SOON for k in ("held", "late") for o in r[k]), len(r["held"]) + len(r["late"]))  # noqa: E731
    text = lambda f, x, y: f"{pct(*f(x))} -> {pct(*f(y))}"  # noqa: E731
    share = lambda x: x[0] / x[1]  # noqa: E731

    def even(what, kind, text_, more_is_worse):
        less, more = changed(b, n, kind)
        better, worse = (less, more) if more_is_worse else (more, less)
        p = sign_p(better, worse)
        return what, not (worse > better and p < 0.05), f"{text_}, better {better}, worse {worse}, p = {p:.3f} (not clearly worse)"
    return [("red all the way", share(over(n["held"])) <= HELD, f"over the line {text(over, b['held'], n['held'])} (at most {HELD:.0%})"),
            even("amber on the way", "late", f"over the line {text(over, b['late'], n['late'])}", True),
            ("not too soon", share(soon(n)) <= SHORT, f"standing > {SOON:.0f} m before the line {text(soon, b, n)} (at most {SHORT:.0%})"),
            even("green all the way", "green", f"driven through {text(over, b['green'], n['green'])}", False)]


def keep(base, mid, new, base_r, new_r):
    """base, mid, new: mc22p's, mc30p's and mc32p's readings of ho_training_town; base_r, new_r: round 27's rulers."""
    rows = [r for r in r29.pictures(base, new) if r[0] not in ("target speed", "red read green")]
    m, n = (rate(r["all"]["lights"], RED, GREEN) for r in (mid, new))
    return rows + [("red read green", n[0] * m[1] <= m[0] * n[1], f"{pct(*m)} (mc30p) -> {pct(*n)} (no more)")] + r29.keep(base_r, new_r)


def towns(base, mid, new, town_base, town_mid, town_new):
    """base, mid, new: mc22p's, mc30p's and mc32p's 84 drives; town_*: the training town's."""
    mid = r29.whole(mid, 2 * r29.CASES * r29.RUNS)
    old = {r[0]: r for r in r29.towns(base, new, town_base, town_new)}
    through = sum(j["r"]["done"] == 1 for j in r29.whole([j for j in town_mid if j["same"] == "all"], r29.QUARTERS * r29.SEEDS))
    (m, n), (hm, hn) = ([r29.world(d, s) for d in (mid, new)] for s in ("all", ""))
    return [("red lights", n["red"] < m["red"] and not hn["red"],
             f"passed with the same picture {m['red']} (mc30p) -> {n['red']} (fewer), as now {hm['red']} -> {hn['red']} (none)"),
            ("contacts", not n["hits"] and not hn["hits"],
             f"same picture {m['hits']} (mc30p) -> {n['hits']}, as now {hm['hits']} -> {hn['hits']} (none)"),
            old["same picture: standing"], old["as now: speed"], (*old["training town"][:2], f"{old['training town'][2]}; mc30p {through}")]


def trained(base, new, folder, share):
    """What differs from mc30p's training and should not."""
    bad = recipe({**OFF, **base}, new, ("out", "init", "dir_share", "red_rule"))
    for k, want in (("dir_share", [f"{folder}={share:g}"]), ("red_rule", "entry")):
        if new.get(k) != want:
            bad[k] = want, new.get(k)
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = {k: sub.add_parser(k) for k in ("stop", "keep", "towns", "routes", "recipe")}
    for k in ("base", "new"):
        p["stop"].add_argument(f"--{k}", required=True)
    p["keep"].add_argument("--read", required=True, help="tools/next_read_report.py's directory")
    p["keep"].add_argument("--rulers", required=True, help="tools/ruler_report.py's directory")
    p["keep"].add_argument("--names", nargs=3, required=True, metavar=("BASE", "MID", "NEW"))
    for k in ("base", "mid", "new", "town_base", "town_mid", "town_new"):
        p["towns"].add_argument(f"--{k}", required=True)
    for k in ("cw", "parked"):
        for w in ("base", "new"):
            p["routes"].add_argument(f"--{k}_{w}", nargs="+", required=True)
    for k in ("stop", "keep", "towns", "routes"):
        p[k].add_argument("--json", required=True)
    for k in ("base", "new", "folder"):
        p["recipe"].add_argument(f"--{k}", required=True)
    p["recipe"].add_argument("--share", type=float, required=True)
    a = ap.parse_args()

    def js(f):
        with open(f) as h:
            return json.load(h)
    if a.what == "stop":
        verdict(stop(js(a.base), js(a.new)), a.json)
    elif a.what == "keep":
        rulers = readings(a.rulers, [a.names[0], a.names[2]])
        verdict(keep(*readings(a.read, a.names).values(), *(x["numbers"] for x in rulers.values())), a.json)
    elif a.what == "towns":
        verdict(towns(*map(js, (a.base, a.mid, a.new, a.town_base, a.town_mid, a.town_new))), a.json)
    elif a.what == "routes":
        verdict(r29.routes(*((load(getattr(a, f"{k}_base")), load(getattr(a, f"{k}_new"))) for k in ("cw", "parked"))), a.json)
    else:
        import torch
        bad = trained(*(torch.load(f, map_location="cpu", weights_only=False)["args"] for f in (a.base, a.new)), a.folder, a.share)
        for k, (b, n) in bad.items():
            print(f"{k}: {str(b)[:200]} -> {str(n)[:200]}")
        if bad:
            sys.exit(f"{a.new} was not trained as round 31 plans")
        print(f"{a.new}: trained like {a.base}, with the red rule 'entry' and {a.folder} as {a.share:.0%} of the samples")


if __name__ == "__main__":
    main()
