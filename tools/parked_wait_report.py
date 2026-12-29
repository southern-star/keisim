"""Round 28's ruler (docs/roadmap.md 2u): waiting behind parked cars right after the car ahead has passed them, on round
27's frozen sets (tools/ruler_report.py). The sets do not say why the expert waits, so `label` drives them again without
pictures, from the same seeds, and writes the cause of every wait next to the frames; it stops unless every frame's
town, episode, step, speed and target are the set's.

  after  the expert's target is < 1 m/s and the car ahead is 0-28 m past the parked cars (collect.py wait_cause "after"),
         at most 22 m behind them, standing or moving: missed where the model's target is > 1 m/s
  go     the car stands (< 0.5 m/s) behind parked cars the expert passes, its target > 2 m/s: missed where the model's is
         < 0.5 m/s

A moment is one group of parked cars in one episode; KeiSim and KeiView count together. Lower is better.

    uv run python tools/parked_wait_report.py label --sets runs/twopc/ruler_r27/sets.json --json runs/twopc/wait_r28_label.json
    KEI_DEVICE=mps uv run python tools/parked_wait_report.py read --label runs/twopc/wait_r28_label.json \\
        --ckpt runs/keipilot_mc27p/last.pt runs/keipilot_mc28p/last.pt --json runs/twopc/wait_r28.json
"""
import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import shlex
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ruler_report import by_moment, diff, mean, model_name, sha256, span, draw  # noqa: E402

REACH = 22.0                    # m behind the parked cars (keisim/parked.py PK_DECIDE)
# round27.sh's recipes of its sets by parked cars (tests/test_round28.py compares them); without a picture the renderer
# makes no difference
_PK = ("--rig wide_narrow --expert_wait_back 2 --jam_fixes 1 --hidden_cars 1 --town_lo 500 --town_hi 900 --ego_cross_rate 0 "
       "--virtual_prob 0 --parked 8 --dart_out 0.6 --near_route 80 --vehicle_spacing 22 45 --focus_yield 0.05 "
       "--focus_parked 30 --focus_reasons yield junction_blocked parked --parked_plain_keep 0.15 --stand_parked 0.6 "
       "--stand_hold 0.6 2.5 --stand_parked_out 0.5 ")
RECIPES = {
    "ho27_pk_rt": _PK + "--workers 5 --town_style roadtypes --frames 8000 --seed 5403",
    "ho27_pk_tp": _PK + "--workers 5 --town_style twophase --frames 8000 --seed 5404",
    "ho27_pk_rt_kv": _PK + "--renderer keiview --episodes_per_town 3 --workers 3 --town_style roadtypes --frames 3000 --seed 5413",
    "ho27_pk_tp_kv": _PK + "--renderer keiview --episodes_per_town 3 --workers 3 --town_style twophase --frames 3000 --seed 5414",
}


# ------------------------------------------------------------------------------------- the same drives, no pictures

def replay(job):
    """One worker of one set again -> [[town, episode, step, v, target, cause or None, group or None], ...]"""
    name, wid, tmp = job
    import collect
    rows = []

    def record(env, writer, rng, v_prob, weather_id, virtual_prob, **_):
        collect.random_offset(rng, virtual_prob)                    # (its draw)
        o, cause = collect.next_parked(env), None
        near = [q for q in env.expert.last_parked or () if q["behind"] < 1.0]
        if o is not None and o["ahead"] <= REACH and min(near, key=lambda q: q["ahead"]) is o:     # beside none
            cause = "go" if o["go"] else collect.wait_cause(env, o)
        rows.append([int(env.town_seed), int(env.episode_seed), int(env._step), float(np.float32(env.world.ego.v)),
                     float(np.float32(env.plan["target_speed"])), cause, None if cause is None else int(o["g"])])

    class NoShards:
        k = 0

        def __init__(self, *_, **__):
            pass

        def flush(self):
            pass
    collect.record, collect.ShardWriter = record, NoShards
    a = collect.parse_args(shlex.split(RECIPES[name]))
    a.renderer = "keisim"                                           # (no picture is drawn: KeiView need not start)
    out = os.path.join(tmp, name)
    os.makedirs(out, exist_ok=True)
    collect.worker(wid, a, a.frames // a.workers + (1 if wid < a.frames % a.workers else 0), out, mp.Value("i", 0))
    return rows


def of_worker(folder, wid):
    """The recorded frames of one worker, in the order they were written."""
    got = {k: [] for k in ("town", "episode", "step", "v", "speed")}
    for f in sorted(glob.glob(os.path.join(folder, f"expert_w{wid:02d}_*.npz"))):
        with np.load(f) as z:
            for k in got:
                got[k].append(z[k])
    return {k: np.concatenate(v) for k, v in got.items()}


def differ(rows, got):
    """How many frames of the replay are not the recorded ones."""
    n = len(got["step"])
    if len(rows) != n:
        return max(n, len(rows))
    r = [np.array([x[k] for x in rows]) for k in range(5)]
    same = np.ones(n, bool)
    for k, x in zip(("town", "episode", "step"), r):
        same &= got[k] == x
    for k, x in zip(("v", "speed"), r[3:]):
        same &= np.abs(got[k] - x) < 1e-5
    return int((~same).sum())


def sets_id(z):
    return hashlib.sha256(json.dumps(z["sets"], sort_keys=True).encode()).hexdigest()


def run_label(a):
    with open(a.sets) as f:
        z = json.load(f)
    jobs = [(n, w) for n, r in RECIPES.items() for w in range(int(r.split("--workers ")[1].split()[0]))]
    with tempfile.TemporaryDirectory() as tmp, mp.get_context("spawn").Pool(a.procs, maxtasksperchild=1) as pool:
        res = dict(zip(jobs, pool.map(replay, [(*j, tmp) for j in jobs], chunksize=1)))
    out, bad = {n: [] for n in RECIPES}, 0
    for (n, w), rows in res.items():
        d = differ(rows, of_worker(os.path.join(z["root"], n), w))
        bad += d
        print(f"{n} worker {w}: {len(rows)} frames, {d} differ from the set", flush=True)
        out[n] += [[r[0], r[1], r[2], r[5], r[6]] for r in rows if r[5]]
    if bad:
        sys.exit(f"the drives are not the sets' ({bad} frames differ): the simulator or collect.py has changed")
    with open(a.json, "w") as f:
        json.dump({"sets": sets_id(z), "root": z["root"], "columns": ["town", "episode", "step", "cause", "group"], "rows": out}, f)
    print("label: ok")


# ------------------------------------------------------------------------------------------------- the models

def cuts(dirs, data, label):
    """{"after", "go": (frames, moment of each, episode of each)} of the loaded sets."""
    at = {(n, *r[:3]): r[3:] for n, rows in label.items() for r in rows}
    town, ep, step = (np.asarray(data[k]).tolist() for k in ("town", "episode", "step"))
    v, sp = np.asarray(data["v"]), np.asarray(data["speed"])
    got, eps = {"after": ([], [], []), "go": ([], [], [])}, {}
    for i, d in enumerate(dirs):
        cause, g = at.get((os.path.basename(d), town[i], ep[i], step[i]), (None, None))
        what = "after" if cause == "after" and sp[i] < 1.0 else "go" if cause == "go" and v[i] < 0.5 and sp[i] > 2.0 else None
        if what:
            for x, y in zip(got[what], (i, g, eps.setdefault((d, town[i], ep[i]), len(eps)))):
                x.append(y)
    return {k: (np.array(i, int), m, e) for k, (i, m, e) in got.items()}


def missed(what, speed):
    return (speed > 1.0 if what == "after" else speed < 0.5).astype(float)


def run_read(a):
    from give_read_report import load, read_out
    with open(a.label) as f:
        lab = json.load(f)
    old = {}
    if os.path.exists(a.json):
        with open(a.json) as f:
            old = json.load(f)
        if old["sets"] != lab["sets"]:
            sys.exit(f"{a.json} was read on other sets")
    res = {"sets": lab["sets"], "models": old.get("models", {})}
    data = None
    for ck in a.ckpt:
        name, sha = model_name(ck), sha256(ck)
        if res["models"].get(name, {}).get("weights") == sha:
            continue
        if data is None:
            data, _, dirs = load([os.path.join(lab["root"], n) for n in RECIPES])
            c = cuts(dirs, data, lab["rows"])
            use = np.unique(np.concatenate([i for i, *_ in c.values()]))
        speed = read_out(ck, data, use, a.device, a.workers)["speed"]
        res["models"][name] = {"weights": sha, **{k: by_moment(missed(k, speed[np.searchsorted(use, i)]), m, e)
                                                  for k, (i, m, e) in c.items()}}
        with open(a.json + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(a.json + ".tmp", a.json)
    show(res, [model_name(c) for c in a.ckpt], a.base)


def show(res, names, base=None):
    for k in ("after", "go"):
        rows = {n: res["models"][n][k] for n in names}
        first = rows[names[0]]
        print(f"{k}: {len(first)} moments, {sum(n for *_, n in first)} frames; missed, % [95 %]")
        for n, r in rows.items():
            lo, hi = span(draw(f"wait {k}", r))
            text = f"  {n:20s} {100 * mean(r):5.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
            if base and n != base:
                d = diff(f"wait {k}", rows[base], r)
                text += f"   {100 * d['diff']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}] against {base}"
            print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("label")
    p.add_argument("--sets", required=True, help="ruler_report.py count --freeze's file")
    p.add_argument("--json", required=True)
    p.add_argument("--procs", type=int, default=10)
    p = sub.add_parser("read")
    p.add_argument("--label", required=True)
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--json", required=True, help="one file for all models; those in it with the same weights are kept")
    p.add_argument("--base", help="the model (its folder's name, one of --ckpt) the others are compared with")
    p.add_argument("--device", default=os.environ.get("KEI_DEVICE", "cuda"))
    p.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"label": run_label, "read": run_read}[a.what](a)


if __name__ == "__main__":
    main()
