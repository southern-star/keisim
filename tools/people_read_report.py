"""Does the model stop for the people past a turn? Miss rates on frames it was not trained on (docs/roadmap.md 2s).

Frames of scripts/collect.py sets that no training uses (round26.sh's HOLD sets: expert mode, --via_signal 1
--people_plain_keep, --ego_cross_rate 0 so that nobody crosses in the middle of a road, --virtual_prob 0), where the
expert stands or slows for people (its reason crosswalk or pedestrian) on a left or right turn (the command):

  moving    the car does 1 m/s or more and is told to stand (< 0.5 m/s); missed where the model's target is > 1 m/s
  standing  the car stands (< 0.5 m/s) and is to stay; missed likewise
  go        no people to wait for, the expert drives on (> 2 m/s); a false stop where the model's target is < 0.5 m/s

A moment is a stretch of such frames of one episode, 3 s or more from the next; rates are means over the moments, with
a 95 % interval from resampled episodes.

    KEI_DEVICE=mps uv run python tools/people_read_report.py --sets data/ho26_cw_tp data/ho26_cw_bj \\
        --ckpt runs/keipilot_mc26p/last.pt runs/keipilot_mc27p/last.pt --json runs/twopc/people_r26.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from keisim.config import CMD_LEFT, CMD_RIGHT  # noqa: E402

PEOPLE = (3, 9)         # keipilot.data's codes of the expert's reasons pedestrian, crosswalk
GAP = 30                # control steps (10 Hz) between two moments of one episode


def moments(src, episode, step):
    """The moment number of each frame."""
    out, k, last = np.zeros(len(step), int), -1, None
    for i in np.lexsort((step, episode, src)):
        key = (src[i], episode[i])
        if last is None or key != last[0] or step[i] - last[1] > GAP:
            k += 1
        out[i], last = k, (key, step[i])
    return out


def scenes(reason, cmd, v, speed):
    """{(kind, turn): mask of its frames}"""
    people = np.isin(reason, PEOPLE)
    kinds = {"moving": people & (v >= 1.0) & (speed < 0.5), "standing": people & (v < 0.5) & (speed < 0.5),
             "go": ~people & (speed > 2.0)}
    turns = {"left": cmd == CMD_LEFT, "right": cmd == CMD_RIGHT, "both": (cmd == CMD_LEFT) | (cmd == CMD_RIGHT)}
    return {(k, t): m & q for k, m in kinds.items() for t, q in turns.items()}


def main():
    from give_read_report import load, rate, read_tta
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--go_frames", type=int, default=2000, help="at most this many of the go frames are read (drawn)")
    ap.add_argument("--device", default=os.environ.get("KEI_DEVICE", "cuda"))
    ap.add_argument("--json")
    a = ap.parse_args()
    data, _, dirs = load(a.sets)
    K = {k: np.asarray(data[k]) for k in ("reason", "cmd", "v", "speed", "episode", "step", "src")}
    cut = scenes(K["reason"], K["cmd"], K["v"], K["speed"])
    go = np.flatnonzero(cut["go", "both"])
    if len(go) > a.go_frames:
        drop = np.random.default_rng(0).permutation(go)[a.go_frames:]
        for t in ("left", "right", "both"):
            cut["go", t] = cut["go", t].copy()
            cut["go", t][drop] = False
    if not cut["moving", "both"].any():
        sys.exit("no moving car that must stop for people past a turn in these sets")
    use = np.flatnonzero(cut["moving", "both"] | cut["standing", "both"] | cut["go", "both"])
    out = {}
    for ck in a.ckpt:
        name = os.path.basename(os.path.dirname(os.path.abspath(ck)))
        tgt = np.full(len(K["v"]), np.nan)
        tgt[use] = read_tta(ck, data, use, a.device)[1]
        out[name] = {}
        print(f"\n{name}: missed (go: false stops), mean over moments [95 %]")
        for (kind, turn), m in cut.items():
            i = np.flatnonzero(m)
            if not len(i):
                continue
            bad = tgt[i] < 0.5 if kind == "go" else tgt[i] > 1.0
            mom = moments(K["src"][i], K["episode"][i], K["step"][i])
            r = rate(bad, mom.tolist(), [(dirs[j], int(K["episode"][j])) for j in i])
            out[name][f"{kind} {turn}"] = r
            print(f"  {kind:9s} {turn:6s} {r[0]:6.1%} [{r[1]:.1%}, {r[2]:.1%}]  moments {r[3]:4d}  frames {r[4]:5d}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
