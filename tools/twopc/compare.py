#!/usr/bin/env python3
"""Two models' evaluate.py results side by side, suite by suite: successes of the old and the new model and the
difference, per group of directories (a machine's results are compared only with that machine's).

  compare.py OLD_TAG NEW_TAG --dirs DIR [DIR...] [--dirs DIR...] [--curve DIR OLD NEW]

A result belongs to a model when its file name starts with the tag and an underscore: runs/eval/mac/
keipilot_mc17p_hold_..._parked.json is mc17p's parked. Only suites that both models have are counted; the others
are listed. --curve: curve_test.py's runs/eval/curve/<OLD>_*.json against <NEW>_*.json (runs ending "finished").
"""
from __future__ import annotations

import argparse
import glob
import json
import os


def results(dirs, tag):
    out = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, f"{tag}_*.json")):
            try:
                s = json.load(open(f))["summary"]
            except (KeyError, ValueError):
                continue
            suite = f"{os.path.basename(d.rstrip('/'))}/{os.path.basename(f)[len(tag) + 1:-5]}"
            out[suite] = (s["status"].get("success", 0), s["routes"])
    return out


def curve(d, tag):
    n = ok = 0
    for f in glob.glob(os.path.join(d, f"{tag}_*.json")):
        for r in json.load(open(f)).get("results", ()):
            n += 1
            ok += r.get("status") == "finished"
    return ok, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--dirs", nargs="+", action="append", required=True, help="one machine's result directories")
    ap.add_argument("--curve", nargs=3, metavar=("DIR", "OLD", "NEW"))
    a = ap.parse_args()
    for dirs in a.dirs:
        old, new = results(dirs, a.old), results(dirs, a.new)
        both = sorted(set(old) & set(new))
        print(f"## {' '.join(dirs)}\n")
        print(f"| suite | {a.old} | {a.new} | diff |\n|---|---|---|---|")
        to = tn = r = 0
        for s in both:
            (o, n), (m, _) = old[s], new[s]
            to, tn, r = to + o, tn + m, r + n
            print(f"| {s} | {o}/{n} | {m}/{n} | {m - o:+d} |")
        print(f"| **all ({len(both)} suites)** | {to}/{r} | {tn}/{r} | {tn - to:+d} |\n")
        for name, only in ((a.old, set(old) - set(new)), (a.new, set(new) - set(old))):
            if only:
                print(f"only {name}: {', '.join(sorted(only))}\n")
    if a.curve:
        d, o, n = a.curve
        (ok_o, n_o), (ok_n, n_n) = curve(d, o), curve(d, n)
        print(f"curve courses (finished): {o} {ok_o}/{n_o}, {n} {ok_n}/{n_n}")


if __name__ == "__main__":
    main()
