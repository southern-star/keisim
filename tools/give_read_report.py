"""Does the model read the cars it has to give way to? Miss rates on frames it was not trained on (roadmap 2q).

Round 22's check (roadmap 2p): where mc23p ran on through a give-way in Sapporo, its yield_tta head mostly read "nobody
for 6 s or more" with the car in view, and it read the frames it was trained on well. This tool measures that directly:

  collect ... : scripts/collect.py with the same arguments, plus a side file per worker (give_*.jsonl in --out) with
                the car with priority that arrives first at the crossing ahead: its distance, bearing, heading, size
                in the first camera and whether the camera has a clear line to it (Traffic.visible_from, cars=True).
                Collect sets that are never trained on, with --mode expert --virtual_prob 0.
  report      : the models' yield_tta on those frames. A frame counts where the ego gives way at a crossing without
                lights, is within --near m of its wait point, moves (> 1 m/s), and a car in view arrives in --lo to --hi s; it is missed where the model reads
                --miss s or more. A moment is one car at one crossing; rates are the mean over moments, so that a slow
                approach does not count more than a quick one. False alarms: nobody within 8 s, the model reads < --hi.
  count       : how many give-ways with a car coming a training set holds, by the ego's turn.

usage:
  uv run python tools/give_read_report.py count data/mc_r22_gw_*
  uv run python tools/give_read_report.py collect --out data/ho_gw_osm --osm_towns osm_sapporo_n ... (collect.py's)
  KEI_DEVICE=mps uv run python tools/give_read_report.py report --sets data/ho_gw_osm --ckpt runs/keipilot_mc23p/last.pt
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import collect  # noqa: E402

from keisim.config import CMD_LEFT, CMD_RIGHT, CMD_STRAIGHT  # noqa: E402
from keisim.traffic import ENTRY_PAST, YIELD_GAP  # noqa: E402

CAR_L, CAR_W = 4.5, 1.75    # m: for the size in the image


def alike(env, conn, p, yaw):
    """Cars in view on the approaches the ego gives way to that take another way through the junction, so that they do
    not count (NPCs have no indicators: the picture is the same): the earliest arrival if they did count, 99: none."""
    w, cam = env.world, env.cfg.camera
    tr, best = w.traffic, 99.0
    seen = tr.visible_from(p, yaw, math.radians(cam.fov_deg) / 2, cam.max_dist, w.town, cars=True)
    for i in np.flatnonzero(seen):
        r, k = tr.route[i], tr.ri[i]
        ys = [y for y in conn.yields if w.town.lanes[y[0]].pred[0] == r[k]]
        if not ys or k + 1 >= len(r) or any(y[0] == r[k + 1] for y in ys):
            continue
        row = tr.yield_tables(visible=np.arange(tr.n) == i)[r[k]][0]
        for y in ys:
            best = min(best, float(tr.min_arrival(conn, w.t, {r[k]: [row[:4] + (y[0],) + row[5:]]}, yields=(y,))))
    return round(best, 2)


def first_car(env, ahead=40.0):
    """The car with priority that arrives first at the next crossing the ego gives way at (a dict), or None."""
    w = env.world
    tr, e = w.traffic, w.ego
    s_front = env.s_ego + e.LENGTH / 2
    for jn in env.route.junctions:
        if jn["s_out"] < s_front:
            continue
        if jn["s_in"] - s_front > ahead:
            return None
        conn = w.town.lanes[jn["lane"]]
        if not conn.yields or conn.wait_s is None:
            return None
        cam = env.cfg.camera
        x, y, yaw = float(e.x), float(e.y), float(e.yaw)
        p = np.array([x + cam.x * math.cos(yaw) - cam.y * math.sin(yaw), y + cam.x * math.sin(yaw) + cam.y * math.cos(yaw)])
        out = {"signalized": bool(jn["signalized"]), "junction": int(jn["junction"]), "turn": conn.turn,
               "d_wait": round(float(jn["s_in"] + conn.wait_s - s_front), 2), "tta": 99.0, "car": None,
               "ego_stop": w.town.lanes[conn.pred[0]].stop_sign_s is not None, "alike": alike(env, conn, p, yaw)}
        ys = list(conn.yields)
        if jn["s_in"] - s_front >= -ENTRY_PAST:     # before the entry also the cars it waits for there
            ys += conn.entry_yields
        def arrival(tab, y):
            return float(tr.min_arrival(conn, w.t, tab, yields=(y,), inside=y in conn.entry_yields))
        tta = min(arrival(tr.yield_tables(), y) for y in ys)
        if tta >= 8.0:
            return out
        out["tta"] = round(tta, 2)
        best = None
        for i in range(tr.n):
            if np.hypot(*(tr.xy[i] - p)) > cam.max_dist:
                continue
            only = np.zeros(tr.n, bool)
            only[i] = True
            tab = tr.yield_tables(visible=only)
            t = min(arrival(tab, y) for y in ys)
            if best is None or t < best[0]:
                best = (t, i)
        if best is None or best[0] > tta + 0.3:      # a bicycle, or a car that only counts with the others about
            return out
        i = best[1]
        d = tr.xy[i] - p
        wrap = lambda a: (math.degrees(a) + 180.0) % 360.0 - 180.0  # noqa: E731
        bearing, dist = wrap(math.atan2(d[1], d[0]) - yaw), float(np.hypot(*d))
        rel = wrap(float(tr.yaw[i]) - yaw)
        a = math.radians(rel - bearing)
        width = CAR_L * abs(math.sin(a)) + CAR_W * abs(math.cos(a))
        seen = tr.visible_from(p, yaw, math.radians(cam.fov_deg) / 2, cam.max_dist, w.town, cars=True)
        # which rule makes the ego wait for it: the crossing lane b it takes, "mirrored" if only because the two turn
        # round the same corner (Lane.mirrored), and whether each of the two comes from a 止まれ line
        tab = tr.yield_tables(visible=np.arange(tr.n) == i)
        y = min(ys, key=lambda q: arrival(tab, q))
        b = w.town.lanes[y[0]]
        out["rule"] = {"mirrored": y[0] in conn.mirrored, "entry": y in conn.entry_yields, "car_turn": b.turn,
                       "car_stop": w.town.lanes[b.pred[0]].stop_sign_s is not None}
        out["car"] = {"i": int(i), "dist": round(dist, 1), "bearing": round(bearing, 1), "rel": round(rel, 1),
                      "v": round(float(tr.v[i]), 1), "deg": round(2 * math.degrees(math.atan(width / 2 / max(dist, 1.0))), 2),
                      "seen": bool(seen[i])}
        return out
    return None


def run_collect(argv):
    """collect.py's main with the side files; expert mode forks its workers, so the patch is in them too."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="expert")
    ap.add_argument("--virtual_prob", type=float, default=0.3)
    a, _ = ap.parse_known_args(argv)
    if a.mode != "expert" or a.virtual_prob != 0:
        sys.exit("collect: needs --mode expert --virtual_prob 0 (the side file describes the real camera's view)")
    if glob.glob(os.path.join(a.out, "*.npz")):
        sys.exit(f"{a.out} has shards already: give an empty --out")
    os.makedirs(a.out, exist_ok=True)
    plain = collect.record

    def record(env, writer, *args, **kw):
        r = plain(env, writer, *args, **kw)
        g = first_car(env)
        if g is not None:
            g.update(episode=int(env.episode_seed), step=int(env._step))
            with open(os.path.join(a.out, f"give_{os.getpid()}.jsonl"), "a") as f:
                f.write(json.dumps(g) + "\n")
        return r

    collect.record = record
    sys.argv = ["collect.py"] + argv
    collect.main()


def side_of(c):
    r = abs(c["rel"])
    return "oncoming" if r > 135 else "side" if r > 45 else "same"


def load(sets):
    """The sets' frames (keipilot.data.load_shards) and, per frame, its side-file line (or None)."""
    from keipilot.data import load_shards
    data, files = load_shards(sets, mmap=True)
    lines = {}
    for d in sets:
        for f in glob.glob(os.path.join(d, "give_*.jsonl")):
            for row in open(f):
                g = json.loads(row)
                lines[os.path.abspath(d), g["episode"], g["step"]] = g
    dirs = [os.path.dirname(os.path.abspath(f)) for f in files]
    ep, st, src = np.asarray(data["episode"]), np.asarray(data["step"]), np.asarray(data["src"])
    return data, [lines.get((dirs[src[i]], int(ep[i]), int(st[i]))) for i in range(len(ep))], [dirs[k] for k in src]


def read_out(ckpt, data, idx, device, workers=0):
    """What the model says on frames idx: {"tta": yield_tta, "speed": target speed (m/s), "speed_err": its error to the
    label, "path_err": mean distance of the path's points to the label's (m), "tl", "tl_label": the light read and
    its label (seen or not, keipilot.data.visible_tl)}."""
    import torch
    from torch.utils.data import DataLoader

    from keipilot.agent import KeiPilotAgent
    from keipilot.data import DrivingDataset
    model = KeiPilotAgent(ckpt, device).model.eval()
    out = defaultdict(list)
    with torch.no_grad():
        for b in DataLoader(DrivingDataset(data, idx, train=False, tl_visible=True), batch_size=64, num_workers=workers):
            b = {k: (x.float() if x.dtype == torch.float64 else x).to(device) for k, x in b.items()}
            o = model(b["img"], b["cmd"], b["tp"], speed=b["v"], img_prev=b["img_prev"], has_prev=b["has_prev"],
                      stand_m=b["stand_m"], stand_known=b["stand_known"], with_seg=False)
            v = model.decode_speed(o["speed_logits"])[0].float()
            for k, x in (("tta", o["yield_tta"].float()), ("speed", v), ("speed_err", (v - b["speed"]).abs()),
                         ("path_err", torch.linalg.norm(o["path"].float() - b["path"], dim=-1).mean(-1)),
                         ("tl", o["tl_logits"].argmax(-1)), ("tl_label", b["tl"])):
                out[k].append(x.cpu())
    return {k: torch.cat(x).numpy() for k, x in out.items()}


def read_tta(ckpt, data, idx, device):
    """The model's yield_tta and target speed on frames idx."""
    o = read_out(ckpt, data, idx, device)
    return o["tta"], o["speed"]


def rate(miss, moment, episode, n_boot=1000):
    """(mean over moments of their share of missed frames, 95 % interval from resampled episodes, moments, frames)."""
    if not len(miss):
        return None
    by, ep_of = defaultdict(list), {}
    for m, k, e in zip(miss, moment, episode):
        by[k].append(m)
        ep_of[k] = e
    eps = defaultdict(list)
    for k, x in by.items():
        eps[ep_of[k]].append(float(np.mean(x)))
    groups = list(eps.values())
    rng = np.random.default_rng(0)
    boot = [np.mean(np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])) for _ in range(n_boot)]
    return float(np.mean([np.mean(x) for x in by.values()])), *np.percentile(boot, [2.5, 97.5]), len(by), len(miss)


def pick(data, lines, lo=1.5, hi=5.0, near=12.0):
    """(frames where the ego gives way to a car in view that arrives in lo to hi s, frames with nobody within 8 s): at
    a crossing without lights, within near m of the wait point, moving."""
    v, lab = np.asarray(data["v"]), np.asarray(data["yield_tta"], np.float32)
    pos, neg = [], []
    for i, g in enumerate(lines):
        if g is None or g["signalized"] or v[i] <= 1.0 or not -1.0 <= g["d_wait"] <= near or not np.isfinite(lab[i]):
            continue
        if g["car"] and g["car"]["seen"] and lo <= g["tta"] < hi:
            pos.append(i)
        elif g["tta"] >= 8.0:
            neg.append(i)
    return np.array(pos, int), np.array(neg, int)


def run_count(argv):
    """What a set of scripts/collect.py holds of give-ways, by the ego's turn: moving frames with a crossing ahead to
    give way at, the share of them with a car due within YIELD_GAP s, and the moments of those (one approach: frames of
    one episode less than 5 s apart). Traffic lights' right turns count too."""
    ap = argparse.ArgumentParser(prog="give_read_report.py count")
    ap.add_argument("sets", nargs="+")
    for d in ap.parse_args(argv).sets:
        rows = defaultdict(list)
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(f)
            q = np.isfinite(z["yield_tta"]) & (z["v"] > 1.0)
            for c, ep, st, y in zip(z["cmd"][q], z["episode"][q], z["step"][q], z["yield_tta"][q]):
                rows[int(c)].append((int(ep), int(st), float(y)))
        print(d)
        for c, name in ((CMD_LEFT, "left"), (CMD_STRAIGHT, "straight"), (CMD_RIGHT, "right")):
            near = sorted(r for r in rows[c] if r[2] < YIELD_GAP)
            moments = sum(i == 0 or r[0] != near[i - 1][0] or r[1] - near[i - 1][1] >= 50 for i, r in enumerate(near))
            print(f"  {name:8s} {len(rows[c]):6d} frames, a car within {YIELD_GAP:g} s in {len(near):5d} "
                  f"({len(near) / max(len(rows[c]), 1):4.0%}), {moments:4d} moments, "
                  f"{len({r[0] for r in near}):4d} episodes")


def run_report(argv):
    ap = argparse.ArgumentParser(prog="give_read_report.py report")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--lo", type=float, default=1.5)
    ap.add_argument("--hi", type=float, default=5.0)
    ap.add_argument("--miss", type=float, default=6.0)
    ap.add_argument("--near", type=float, default=12.0, help="m: only frames this close to the wait point")
    ap.add_argument("--device", default=os.environ.get("KEI_DEVICE", "cuda"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    data, lines, dirs = load(a.sets)
    pos, neg = pick(data, lines, a.lo, a.hi, a.near)
    if not len(pos):
        sys.exit("no frame with a car in view to give way to")
    where = lambda i: (dirs[i], int(data["episode"][i]), lines[i]["junction"])  # noqa: E731
    mom = [where(i) + (lines[i]["car"]["i"],) for i in pos]
    ep, ep_n = [m[:2] for m in mom], [where(i)[:2] for i in neg]
    car = [lines[i]["car"] for i in pos]
    side, dist = np.array([side_of(c) for c in car]), np.array([c["dist"] for c in car])
    cuts = [("all", np.ones(len(pos), bool))]
    cuts += [(os.path.basename(d.rstrip("/")), np.array([m[0] == os.path.abspath(d) for m in mom])) for d in a.sets]
    for s in ("side", "oncoming"):
        cuts += [(s, side == s)]
        cuts += [(f"{s} {lo}-{hi} m", (side == s) & (dist >= lo) & (dist < hi)) for lo, hi in ((0, 20), (20, 30), (30, 40), (40, 110))]
    rule = [lines[i].get("rule") for i in pos]
    if all(rule):       # sets collected before the side file held the rule have none
        # the ego on the priority road, turning right round the corner where a car comes left out of a 止まれ road: it
        # waits for it only because the two bodies pass closely, and nothing in the picture says the car turns left
        corner = np.array([q["mirrored"] and q["car_stop"] for q in rule])
        turn = np.array([lines[i]["turn"] for i in pos])
        cuts += [("car out of a side road", corner), ("all but those", ~corner)]
        cuts += [(f"  ego turns {t}" if t != "straight" else "  ego straight on", ~corner & (turn == t)) for t in ("left", "straight", "right")]
    print(f"{len(pos)} frames, {len(set(mom))} moments, {len(set(ep))} episodes with a car in view arriving in "
          f"{a.lo:g}-{a.hi:g} s; {len(neg)} frames with nobody within 8 s")
    out = {}
    for ck in a.ckpt:
        name = os.path.basename(os.path.dirname(os.path.abspath(ck)))
        t, _ = read_tta(ck, data, np.concatenate([pos, neg]), a.device)
        miss, wrong = t[:len(pos)] >= a.miss, t[len(pos):] < a.hi
        out[name] = {}
        print(f"\n{name}: read {a.miss:g} s or more (missed), mean over moments [95 %]")
        for label, m in cuts:
            r = rate(miss[m], [k for k, q in zip(mom, m) if q], [k for k, q in zip(ep, m) if q])
            if r:
                out[name][label] = r
                print(f"  {label:28s} {r[0]:5.0%} [{r[1]:.0%}, {r[2]:.0%}]  moments {r[3]:4d}  frames {r[4]:5d}")
        if len(neg):
            r = rate(wrong, [where(i) for i in neg], ep_n)
            out[name]["false alarm"] = r
            print(f"  {'false alarm (reads < ' + format(a.hi, 'g') + ' s)':28s} {r[0]:5.1%} [{r[1]:.1%}, {r[2]:.1%}]  "
                  f"approaches {r[3]}  frames {r[4]}")
            turn_n = np.array([lines[i].get("turn", "") for i in neg])
            for t_ in ("left", "straight", "right"):
                m = turn_n == t_
                r = rate(wrong[m], [where(i) for i in neg[m]], [k for k, q in zip(ep_n, m) if q])
                if r:
                    out[name][f"false alarm {t_}"] = r
                    print(f"    {'ego turns ' + t_ if t_ != 'straight' else 'ego straight on':26s} {r[0]:5.1%} "
                          f"[{r[1]:.1%}, {r[2]:.1%}]  approaches {r[3]}  frames {r[4]}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("collect", "count", "report"):
        sys.exit(__doc__)
    {"collect": run_collect, "count": run_count, "report": run_report}[sys.argv[1]](sys.argv[2:])
