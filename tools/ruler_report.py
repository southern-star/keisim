"""The fixed rulers of round 27 on (docs/multicam/rounds/README.md): what several models say on the same frames, in towns
no training uses, driven by the expert. All rates are misses: lower is better.

  moving    the car does 1 m/s or more, the expert's target is < 0.5 m/s: missed where the model's target is > 1 m/s
  standing  the car stands (< 0.5 m/s) and the expert's target is < 0.5 m/s: missed likewise
  go        the car stands and the expert's target is > 2 m/s: missed where the model's target is < 0.5 m/s

"moving" and "standing" count only where the expert's reason is the topic's (people: pedestrian, crosswalk; light:
red_light; parked: parked). "give" is tools/give_read_report.py's miss (a car in view that arrives in 1.5-5 s, read as
6 s or more) and its false alarms. "drive" is the error of the target speed (m/s) and of the path (m) on plain driving.
A moment is a stretch of such frames of one episode, 3 s or more from the next (give: one car at one crossing); numbers
are means over the moments. The episodes are drawn again DRAWS times, the same draws for every model, so the difference
of two models has its own interval, narrower than the two models' own.

  count   how many moments the sets hold for each number, before any model reads them. --freeze FILE writes the list of
          sets with their commit and sha256 when every main number has enough (last line "count: ok"), else the last
          line is "count: short SET ...": the sets to add to (their _x1, _x2, ... are read with them)
  read    the models on the frozen sets, one JSON per model (skipped when it is there for the same weights and sets)
  table   the numbers of the models read, and the differences --diff BASE:NEW

    uv run python tools/ruler_report.py count --freeze runs/twopc/ruler_r27/sets.json
    KEI_DEVICE=mps uv run python tools/ruler_report.py read --sets runs/twopc/ruler_r27/sets.json \\
        --dir runs/twopc/ruler_r27 --ckpt runs/keipilot_mc26p/last.pt runs/keipilot_mc27p/last.pt
    uv run python tools/ruler_report.py table --dir runs/twopc/ruler_r27 --models keipilot_mc26p keipilot_mc27p \\
        --diff keipilot_mc26p:keipilot_mc27p
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import sys
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from people_read_report import PEOPLE, moments  # noqa: E402

DRAWS = 10_000
MISS_TTA, GIVE_HI = 6.0, 5.0            # s, give_read_report.py report's --miss and --hi
RED_LIGHT, PARKED = (4,), (11,)         # scripts/collect.py REASONS
MIN_MOMENTS = {"sim": 100, "kv": 50}    # a main number needs this many
TL = ("red", "yellow", "green", "none", "arrow")        # keipilot.data.visible_tl
# topic, renderer -> its sets; those of FIXED were collected before round 27 and stay as they are
SETS = {
    ("give", "sim"): ("ho9_gw_sapporo", "ho9_gw_nishioi"),
    ("people", "sim"): ("ho26_cw_tp", "ho26_cw_bj"),
    ("people", "kv"): ("ho27_cw_tp_kv", "ho27_cw_bj_kv"),
    ("light", "sim"): ("ho27_tl_tp", "ho27_tl_bj"),
    ("light", "kv"): ("ho27_tl_tp_kv", "ho27_tl_bj_kv"),
    ("parked", "sim"): ("ho27_pk_rt", "ho27_pk_tp"),
    ("parked", "kv"): ("ho27_pk_rt_kv", "ho27_pk_tp_kv"),
    ("drive", "sim"): ("ho27_dr_rt", "ho27_dr_su"),
}
FIXED = SETS["give", "sim"] + SETS["people", "sim"]
REASON = {"people": PEOPLE, "light": RED_LIGHT, "parked": PARKED}
MAIN = ("give sim miss", "people sim moving", "people kv moving", "light sim moving", "light kv moving",
        "parked sim go", "parked kv go")
WATCH = tuple(f"{t} {r} standing" for t in ("people", "light", "parked") for r in ("sim", "kv")) + (
    "give sim false", "drive sim speed", "drive sim path")


def names(key, root="data"):
    """The sets of SETS[key] and the ones added to them (NAME_x1, NAME_x2, ...), finished ones only for these."""
    out = []
    for n in SETS[key]:
        more = sorted(glob.glob(os.path.join(root, f"{n}_x[1-9]", ".done")))
        out += [n] + [os.path.basename(os.path.dirname(d)) for d in more]
    return out


def cuts(topic, render, data, lines, dirs):
    """{number: (frames, moment of each, episode of each)}: the frames each number of the topic is made of."""
    ep_of = {}
    ep = np.array([ep_of.setdefault(k, len(ep_of)) for k in
                   zip(dirs, np.asarray(data["town"]).tolist(), np.asarray(data["episode"]).tolist())], int)
    v, speed, reason = (np.asarray(data[k]) for k in ("v", "speed", "reason"))
    every = np.zeros(len(v), int)
    out = {}

    def add(what, i, mom=None):
        if len(i):
            out[f"{topic} {render} {what}"] = i, (moments(every[i], ep[i], np.asarray(data["step"])[i]).tolist()
                                                  if mom is None else mom), ep[i].tolist()
    if topic == "give":
        from give_read_report import pick
        pos, neg = pick(data, lines, hi=GIVE_HI)
        add("miss", pos, [(int(ep[i]), lines[i]["junction"], lines[i]["car"]["i"]) for i in pos])
        add("false", neg, [(int(ep[i]), lines[i]["junction"]) for i in neg])
    elif topic == "drive":
        for what in ("speed", "path"):
            add(what, np.arange(len(v)))
    else:
        mine = np.isin(reason, REASON[topic]) & (speed < 0.5)
        add("moving", np.flatnonzero(mine & (v >= 1.0)))
        add("standing", np.flatnonzero(mine & (v < 0.5)))
        add("go", np.flatnonzero((v < 0.5) & (speed > 2.0)))
    return out


def failures(number, o):
    """Per frame, from give_read_report.read_out's fields: missed (0 or 1), or the error for drive."""
    kind = number.rsplit(" ", 1)[1]
    return {"moving": lambda: o["speed"] > 1.0, "standing": lambda: o["speed"] > 1.0, "go": lambda: o["speed"] < 0.5,
            "miss": lambda: o["tta"] >= MISS_TTA, "false": lambda: o["tta"] < GIVE_HI,
            "speed": lambda: o["speed_err"], "path": lambda: o["path_err"]}[kind]().astype(float)


def by_moment(values, mom, ep):
    """[(episode, mean over the moment's frames, frames)], in the moments' order of appearance."""
    out = {}
    for x, m, e in zip(values, mom, ep):
        r = out.setdefault((e, m), [e, 0.0, 0])
        r[1] += float(x)
        r[2] += 1
    return [(e, s / n, n) for e, s, n in out.values()]


def draw(number, rows, n=DRAWS):
    """n means over the moments, each from episodes drawn again. The draws depend on the number and on how many
    episodes there are, so two models read on the same frames get the same episodes in draw k."""
    eps = list(dict.fromkeys(e for e, *_ in rows))
    at = {e: k for k, e in enumerate(eps)}
    s, c = np.zeros(len(eps)), np.zeros(len(eps))
    for e, x, _ in rows:
        s[at[e]] += x
        c[at[e]] += 1
    idx = np.random.default_rng(zlib.crc32(number.encode())).integers(len(eps), size=(n, len(eps)))
    return s[idx].sum(1) / c[idx].sum(1)


def mean(rows):
    return float(np.mean([x for _, x, _ in rows]))


def span(x, width=95):
    lo, hi = np.percentile(x, [(100 - width) / 2, (100 + width) / 2])
    return float(lo), float(hi)


def same_moments(number, a, b):
    if [(e, n) for e, _, n in a] != [(e, n) for e, _, n in b]:
        raise SystemExit(f"{number}: the two models were not read on the same frames")


def diff(number, base, new):
    """new - base of one number: {"base", "new", "diff", "ci95", "ci99"}."""
    same_moments(number, base, new)
    d = draw(number, new) - draw(number, base)
    return {"base": mean(base), "new": mean(new), "diff": mean(new) - mean(base), "ci95": span(d), "ci99": span(d, 99)}


def average(numbers, base, new):
    """The same for the plain mean of several numbers ({number: rows} of the two models)."""
    if not numbers:
        raise SystemExit("no number to average")
    d = np.zeros(DRAWS)
    for k in numbers:
        same_moments(k, base[k], new[k])
        d += (draw(k, new[k]) - draw(k, base[k])) / len(numbers)
    b, n = (float(np.mean([mean(m[k]) for k in numbers])) for m in (base, new))
    return {"base": b, "new": n, "ratio": n / b if b else float("inf"), "diff": n - b, "ci95": span(d), "ci99": span(d, 99)}


# ---------------------------------------------------------------------------------------------- the sets, frozen

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def describe(path):
    """What tells one set from another with the same name."""
    files = sorted(glob.glob(os.path.join(path, "*.npz")) + glob.glob(os.path.join(path, "give_*.jsonl")) +
                   glob.glob(os.path.join(path, "meta.json")))
    with open(os.path.join(path, ".done")) as f:
        return {"done": f.read().strip(), "files": {os.path.basename(x): sha256(x) for x in files}}


def load_topic(key, root, sets):
    from give_read_report import load
    data, lines, dirs = load([os.path.join(root, n) for n in sets])
    return data, lines, dirs


def run_count(a):
    missing = [n for k in SETS for n in SETS[k] if not os.path.exists(os.path.join(a.root, n, ".done"))]
    if missing:
        sys.exit(f"not collected: {' '.join(missing)}")
    short, numbers, sets = [], {}, {}
    for key in SETS:
        use = names(key, a.root)
        data, lines, dirs = load_topic(key, a.root, use)
        print(f"\n{' '.join(key)}: {', '.join(use)}, {len(dirs)} frames")
        got = cuts(*key, data, lines, dirs)
        need = a.min_sim if key[1] == "sim" else a.min_kv
        for number in [k for k in MAIN + WATCH if k.startswith(" ".join(key) + " ")] + [k for k in got if k not in MAIN + WATCH]:
            i, mom, ep = got.get(number, ((), (), ()))
            n = len(set(zip(ep, mom)))
            numbers[number] = {"moments": n, "episodes": len(set(ep)), "frames": len(i)}
            low = number in MAIN and n < need
            if low:
                short += SETS[key]
            print(f"  {number:20s} moments {n:5d}  episodes {len(set(ep)):4d}  frames {len(i):6d}"
                  + (f"  SHORT, {need} needed" if low else ""))
        sets.update({n: describe(os.path.join(a.root, n)) for n in use} if a.freeze and not short else {})
    if short:
        print(f"count: short {' '.join(short)}")
        return
    if a.freeze:
        with open(a.freeze, "w") as f:
            json.dump({"root": a.root, "sets": sets, "numbers": numbers}, f, indent=1)
    print("count: ok")


def frozen(path):
    """The list count --freeze wrote; stops when a set is not what it was, or one was added."""
    with open(path) as f:
        z = json.load(f)
    now = [n for k in SETS for n in names(k, z["root"])]
    if sorted(now) != sorted(z["sets"]):
        sys.exit(f"the sets are not the frozen ones: {sorted(set(now) ^ set(z['sets']))}")
    for n, d in z["sets"].items():
        if describe(os.path.join(z["root"], n)) != d:
            sys.exit(f"{n} is not the set that was frozen")
    return z, hashlib.sha256(json.dumps(z["sets"], sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------- the models

def model_name(ckpt):
    return os.path.basename(os.path.dirname(os.path.abspath(ckpt)))


def run_read(a):
    from give_read_report import read_out
    z, sets_id = frozen(a.sets)
    todo = {}
    for ck in a.ckpt:
        sha = sha256(ck)
        out = os.path.join(a.dir, model_name(ck) + ".json")
        if os.path.exists(out):
            with open(out) as f:
                old = json.load(f)
            if (old["weights"], old["sets"]) == (sha, sets_id):
                print(f"{model_name(ck)}: there")
                continue
        todo[ck] = {"model": model_name(ck), "weights": sha, "sets": sets_id, "machine": f"{platform.node()} {a.device}",
                    "numbers": {}, "light": {}}
    for key in SETS if todo else ():
        data, lines, dirs = load_topic(key, z["root"], names(key, z["root"]))
        got = cuts(*key, data, lines, dirs)
        use = np.unique(np.concatenate([i for i, *_ in got.values()]))
        for ck, r in todo.items():
            o = read_out(ck, data, use, a.device, a.workers)
            for number, (i, mom, ep) in got.items():
                at = np.searchsorted(use, i)
                r["numbers"][number] = by_moment(failures(number, {k: x[at] for k, x in o.items()}), mom, ep)
            if key[0] == "drive":
                t = np.zeros((len(TL), len(TL)), int)
                np.add.at(t, (o["tl_label"].astype(int), o["tl"].astype(int)), 1)
                r["light"] = {"rows": "label", "columns": "read", "classes": TL, "frames": t.tolist()}
            print(f"{r['model']}: {' '.join(key)}, {len(use)} frames", flush=True)
    os.makedirs(a.dir, exist_ok=True)
    for r in todo.values():
        out = os.path.join(a.dir, r["model"] + ".json")
        with open(out + ".tmp", "w") as f:
            json.dump(r, f)
        os.replace(out + ".tmp", out)


def readings(folder, models):
    """{model: what `read` wrote}, all from the same sets and the same machine."""
    out = {}
    for m in models:
        with open(os.path.join(folder, m + ".json")) as f:
            out[m] = json.load(f)
    for k in ("sets", "machine"):
        if len({r[k] for r in out.values()}) > 1:
            raise SystemExit(f"read with different {k}: " + ", ".join(f"{m} {r[k][:40]}" for m, r in out.items()))
    return out


def show(number, x, sign=False):
    if number.startswith("drive"):
        return f"{x:+.3f}" if sign else f"{x:.3f}"
    return f"{100 * x:+.1f}" if sign else f"{100 * x:.1f}"


def short_name(m):
    return m.removeprefix("keipilot_")


def run_table(a):
    r = readings(a.dir, a.models)
    first = r[a.models[0]]["numbers"]
    rest = [k for k in first if k not in MAIN + WATCH]
    print("misses in % (drive: m/s and m), mean over the moments [95 %]; lower is better")
    print(f"{'':20s} {'moments':>8s}  " + "  ".join(f"{short_name(m):>19s}" for m in a.models))
    for title, group in (("main", MAIN), ("watched", WATCH), ("for the record", rest)):
        print(title)
        for k in group:
            if k not in first:
                print(f"  {k:18s} no frames")
                continue
            cells = []
            for m in a.models:
                rows = r[m]["numbers"][k]
                same_moments(k, first[k], rows)
                lo, hi = span(draw(k, rows))
                cells.append(f"{show(k, mean(rows))} [{show(k, lo)}, {show(k, hi)}]")
            print(f"  {k:18s} {len(first[k]):8d}  " + "  ".join(f"{c:>19s}" for c in cells))
    for pair in a.diff:
        base, new = pair.split(":")
        print(f"\n{short_name(new)} - {short_name(base)}, the same episodes drawn for both [95 %]")
        for k in MAIN + WATCH:
            if k in first:
                d = diff(k, r[base]["numbers"][k], r[new]["numbers"][k])
                print(f"  {k:18s} {show(k, d['diff'], True):>7s} [{show(k, d['ci95'][0], True)}, {show(k, d['ci95'][1], True)}]"
                      + ("" if d["ci95"][0] <= 0 <= d["ci95"][1] else "  *"))
    for m in a.models:
        t = r[m]["light"]
        print(f"\n{short_name(m)}: the light on plain driving, label (rows) and read (columns), frames")
        print(f"  {'':8s}" + "".join(f"{c:>8s}" for c in t["classes"]))
        for c, row in zip(t["classes"], t["frames"]):
            print(f"  {c:8s}" + "".join(f"{x:8d}" for x in row))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("count")
    p.add_argument("--root", default="data")
    p.add_argument("--freeze")
    p.add_argument("--min_sim", type=int, default=MIN_MOMENTS["sim"], help="moments a main number needs in KeiSim")
    p.add_argument("--min_kv", type=int, default=MIN_MOMENTS["kv"], help="and in KeiView")
    p = sub.add_parser("read")
    p.add_argument("--sets", required=True, help="count --freeze's file")
    p.add_argument("--dir", required=True)
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--device", default=os.environ.get("KEI_DEVICE", "cuda"))
    p.add_argument("--workers", type=int, default=4, help="processes that decode the pictures")
    p = sub.add_parser("table")
    p.add_argument("--dir", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--diff", nargs="*", default=[], metavar="BASE:NEW")
    a = ap.parse_args()
    {"count": run_count, "read": run_read, "table": run_table}[a.what](a)


if __name__ == "__main__":
    main()
