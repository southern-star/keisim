#!/usr/bin/env python3
"""Wall times of a two-machine round from the files tools/twopc/twopc.sh's `stage` writes (one per machine):
each stage's time, each machine's busy time, and the round's time without the one-time stages (base_*, the
baseline of the old model) and the waits (wait_*).

The round's time is put together from the stages, not read off the clock, because the baseline runs in the
middle on the Mac: the longer of the two collections (Mac: collect + push, 3060 PC: collect_kv) + train + pull +
the longer of the two evaluations (Mac: eval_ks + lat + eval_kvmac, the KeiView suite it took over in round 17;
3060 PC: eval_kv + curve).

  uv run python tools/twopc/times_report.py runs/twopc/times.tsv runs/twopc/times_gpu.tsv [--round r16p]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict


def hm(s):
    s = int(round(s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--round", default=None, help="only this round (default: all rows)")
    args = ap.parse_args()
    secs = defaultdict(float)          # (machine, stage) -> seconds over all attempts
    fails = defaultdict(int)
    order = []
    for f in args.files:
        for line in open(f):
            p = line.rstrip("\n").split("\t")
            if len(p) != 7 or (args.round and p[0] != args.round):
                continue
            _, host, st, _, _, s, rc = p
            k = (host, st)
            if k not in secs:
                order.append(k)
            secs[k] += float(s)
            fails[k] += rc != "0"
    if not order:
        sys.exit("no rows")
    print(f"{'machine':<16} {'stage':<14} {'time':>9}  failed attempts")
    busy = defaultdict(float)
    for k in order:
        print(f"{k[0]:<16} {k[1]:<14} {hm(secs[k]):>9}  {fails[k] or ''}")
        if not k[1].startswith("wait_"):
            busy[k[0]] += secs[k]
    print()
    for h, s in busy.items():
        print(f"busy {h}: {hm(s)} (waits left out)")
    by = defaultdict(float)
    for (h, st), s in secs.items():
        by[st] += s
    ev = max(by["eval_ks"] + by["lat"] + by["eval_kvmac"], by["eval_kv"] + by["curve"])
    col = max(by["collect"] + by["push"], by["collect_kv"])
    rnd = col + by["train"] + by["pull"] + ev
    print(f"round without the baseline: {hm(rnd)} = collection {hm(col)} + train {hm(by['train'])}"
          f" + pull {hm(by['pull'])} + evaluation {hm(ev)}")
    base = sum(s for st, s in by.items() if st.startswith("base_"))
    if base:
        print(f"baseline (once): {hm(base)}")


if __name__ == "__main__":
    main()
