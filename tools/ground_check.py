"""How the ground a model sees (navigation P4c: keipilot.agent.KeiPilotAgent.ground, e.g. ReconView's mc14d) compares
with KeiView's true labels and depth, along one route of scripts/guide_walk.py (docs/learned_map/gpu_runs.md).

  uv run tools/ground_check.py --ckpt runs/keipilot_mc14d/last.pt --osm_town osm_nishioi --episode 100 --out DIR
  uv run tools/ground_check.py --ckpt runs/keipilot_mc14d/last.pt --town 1010 --episode 9990 --out DIR   # nav suite
  python tools/ground_check.py --stand_in --town 1010 --episode 9990     # no KeiView, no model: checks the tool itself

The car is put along the route every --step m (no traffic, the static town), and at every pose KeiView draws the
rig's images with their true labels and depth, and the model gives its labels and depth of the images. Then:
- pixels: per camera and distance band (the true depth), of the pixels the true labels call ground (road, walk, other
  ground: keisim/localmap.py GROUND_OF), the share the model calls the same, another ground class, or not ground
  (hidden); of the true road, what the model calls it; the model's depth there (median relative error and bias, the
  share with no surface, the share CameraLocalMap's height test GROUND_Z keeps).
- the grid: CameraLocalMaps built from both at the same poses, their cells' classes (truth x model), and the shift of
  the model's road cells that fits the true road best (a shift would be a reading error, not the model's).
- the walk (unless --no_walk): scripts/guide_walk.py's measurement of the route (keisim/fusion.py walk, the fused
  guidance) with the oracle's, the truth's and the model's ground, per 50 m of the route: the target point (tp), the
  route ahead (pts) and the distance to the destination (goal) off from the world route's, and the offset's error;
  and the junctions and missing exits each found.
- with --out: summary.json, and pictures of three poses (the images, both labels as ground classes, both depths; the
  grids of the oracle, the truth and the model).
- with --trace M: the walk's every keyframe up to M m of the route, for the truth and the model (keisim/fusion.py
  measure_offset and the car's place on the map's line, Tracer), and with --out pictures of their grids with the map's
  roads over them (trace_*m.png: where the model's offset first goes more than 3 m wrong, the keyframe before, and its
  worst).
- with --wide_see M: the walk also with the model's ground of the wide camera only up to M m (the far ground it gets
  wrong most, the pixel table's 20-40 m bands).

  uv run tools/ground_check.py --osm_town osm_nishioi --episode 100 --trace 120 --wide_see 20 --out DIR
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import guide_walk as GW  # noqa: E402
from keisim.config import CAMERA_RIGS  # noqa: E402
from keisim.localmap import (GROUND_OF, GROUND_Z, OTHER, ROAD, SOLID, UNSEEN, WALK, CameraLocalMap,  # noqa: E402
                             OracleLocalMap, View, draw, empty_scene, half_res)
from keisim.navigation import nav_map_of, trip_route  # noqa: E402
from keisim.render import rays as RY  # noqa: E402

BANDS = ((0, 10), (10, 20), (20, 30), (30, 40))
NAMES = {UNSEEN: "hidden", ROAD: "road", WALK: "walk", OTHER: "other", SOLID: "solid"}
PAL = np.array([[0, 0, 0], [110, 110, 110], [200, 200, 200], [80, 140, 90], [60, 90, 150]], np.uint8)   # as draw()


def stand_in(town, cams):
    """(a KeiView stand-in drawn by KeiSim's renderers with the flat ground's depth, a 'model' giving back the true
    labels and depth): the tool's own check, without KeiView or a model."""
    from keisim.render.camera import StaticScene, make_weather
    from keisim.render.maptex import MapTexture
    from keisim.render.rig import make_renderer
    tex, static = MapTexture(town), StaticScene(town)
    rend = [make_renderer(town, tex, static, c) for c in cams]
    weather = make_weather("noon", np.random.default_rng(0))
    last = {}

    class FakeKV:
        def load_town(self, *a):
            pass

        def render_rig_depth(self, pose, sc, t, want_rgb=True, want_seg=True):
            imgs, deps = [], []
            for c, r in zip(cams, rend):
                bgr, seg = r.render(pose, sc, weather, want_rgb=True, want_seg=True)
                C, _ = RY.level_frame(c, *pose)
                d = RY.camera_rays(c)
                deps.append(RY.encode_depth(np.where(d[..., 1] > 1e-6, C[2] / np.maximum(d[..., 1], 1e-9), 0.0)))
                imgs.append((bgr, seg))
            last["v"] = imgs, deps
            return imgs, deps

    def ground(bgrs):
        imgs, deps = last["v"]
        return [(half_res(s), RY.decode_depth(half_res(d))) for (_, s), d in zip(imgs, deps)]
    return FakeKV(), ground


class Pixels:
    """The per-camera, per-band counts of the pixel comparison."""

    def __init__(self, cams):
        self.cams = cams
        self.rays = {id(c): RY.camera_rays(c, 2) for c in cams}
        self.c = {(c.name, b): {"ground": 0, "same": 0, "other_ground": 0, "hidden": 0,
                                "road": 0, **{f"road_as_{n}": 0 for n in ("road", "walk", "other", "hidden")},
                                "model_road": 0, "model_road_true": 0,
                                "depth_n": 0, "no_surface": 0, "kept": 0} for c in cams for b in range(len(BANDS))}
        self.rel = {k: [] for k in self.c}

    def add(self, truth, model):
        for cam, t, m in zip(self.cams, truth, model):
            gt, gm = GROUND_OF[t.seg], GROUND_OF[m.seg]
            dt, dm = t.depth, m.depth
            H = RY.level_frame(cam, 0.0, 0.0, 0.0)[0][2]
            z = H - dm * self.rays[id(cam)][..., 1]
            for b, (lo, hi) in enumerate(BANDS):
                c, band = self.c[(cam.name, b)], (dt > lo) & (dt <= hi)
                sel = band & (gt != UNSEEN)
                g, h = gt[sel], gm[sel]
                c["ground"] += int(sel.sum())
                c["same"] += int((h == g).sum())
                c["hidden"] += int((h == UNSEEN).sum())
                c["other_ground"] += int(((h != UNSEEN) & (h != g)).sum())
                road = band & (gt == ROAD)
                c["road"] += int(road.sum())
                for k, n in ((ROAD, "road"), (WALK, "walk"), (OTHER, "other"), (UNSEEN, "hidden")):
                    c[f"road_as_{n}"] += int((gm[road] == k).sum())
                mr = band & (gm == ROAD)
                c["model_road"] += int(mr.sum())
                c["model_road_true"] += int((gt[mr] == ROAD).sum())
                c["depth_n"] += int(sel.sum())
                c["no_surface"] += int((sel & (dm <= 0)).sum())
                c["kept"] += int((sel & (dm > 0) & (np.abs(z) < GROUND_Z)).sum())
                both = sel & (dm > 0)
                self.rel[(cam.name, b)].append(((dm[both] - dt[both]) / dt[both]).astype(np.float32))

    def summary(self):
        out = {}
        for (cam, b), c in self.c.items():
            r = np.concatenate(self.rel[(cam, b)]) if self.rel[(cam, b)] else np.zeros(0)
            pct = lambda a, n: round(100.0 * a / n, 1) if n else None          # noqa: E731
            out.setdefault(cam, {})[f"{BANDS[b][0]}-{BANDS[b][1]} m"] = {
                "ground px": c["ground"], "same %": pct(c["same"], c["ground"]),
                "other ground %": pct(c["other_ground"], c["ground"]), "hidden %": pct(c["hidden"], c["ground"]),
                **{f"true road as {n} %": pct(c[f"road_as_{n}"], c["road"])
                   for n in ("road", "walk", "other", "hidden")},
                "model road that is road %": pct(c["model_road_true"], c["model_road"]),
                "depth abs rel % (median)": round(100.0 * float(np.median(np.abs(r))), 1) if len(r) else None,
                "depth bias % (median)": round(100.0 * float(np.median(r)), 1) if len(r) else None,
                "no surface %": pct(c["no_surface"], c["depth_n"]),
                "kept by the height test %": pct(c["kept"], c["depth_n"])}
        return out


def grid_compare(lt, lm, shift=6):
    """Cells seen by both CameraLocalMaps: (confusion truth x model, the road IoU, the best shift of the model's road
    in cells (dr, dc) and its IoU)."""
    seen = (lt.seen_k > -10 ** 6) & (lm.seen_k > -10 ** 6)
    rr, cc = np.nonzero(seen)
    if not len(rr):
        return None
    r0, r1, c0, c1 = rr.min() - shift, rr.max() + shift + 1, cc.min() - shift, cc.max() + shift + 1
    A, B = lt._cls[r0:r1, c0:c1], lm._cls[r0:r1, c0:c1]
    S = seen[r0:r1, c0:c1]
    conf = np.zeros((5, 5), int)
    np.add.at(conf, (A[S], B[S]), 1)
    best, iou0 = (0, 0, -1.0), None
    for dr in range(-shift, shift + 1):
        for dc in range(-shift, shift + 1):
            b = np.roll(np.roll(B == ROAD, dr, 0), dc, 1)
            s = S & np.roll(np.roll(S, dr, 0), dc, 1)
            a = (A == ROAD) & s
            iou = float((a & b & s).sum()) / max(1, int(((a | b) & s).sum()))
            if (dr, dc) == (0, 0):
                iou0 = iou
            if iou > best[2]:
                best = (dr, dc, iou)
    return conf, iou0, best


def picture(bgr, truth, model, grids):
    rows = []
    for b, t, m in zip(bgr, truth, model):
        h, w = t.seg.shape
        img = cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA)
        dep = [cv2.cvtColor(np.clip(255.0 - 4.0 * d, 0, 255).astype(np.uint8) * (d > 0), cv2.COLOR_GRAY2BGR)
               for d in (t.depth, m.depth)]
        rows.append(np.hstack([img, PAL[GROUND_OF[t.seg]], PAL[GROUND_OF[m.seg]], *dep]))
    top = np.vstack(rows)
    g = np.hstack([cv2.copyMakeBorder(draw(x, 2), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                   for x in grids])
    W = max(top.shape[1], g.shape[1])
    pad = lambda a: cv2.copyMakeBorder(a, 0, 0, 0, W - a.shape[1], cv2.BORDER_CONSTANT)       # noqa: E731
    return np.vstack([pad(top), pad(g)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="runs/keipilot_mc14d/last.pt", help="a checkpoint with the depth head")
    ap.add_argument("--town", type=int, default=None, help="a town of the nav suite (1010-1019)")
    ap.add_argument("--osm_town", default=None, help="a real town (e.g. osm_nishioi)")
    ap.add_argument("--episode", type=int, default=None, help="the route's episode (default 100, nav towns 9990)")
    ap.add_argument("--condition", default="map", help="the map condition the route is planned on")
    ap.add_argument("--step", type=float, default=2.0, help="m between poses (2: every keyframe)")
    ap.add_argument("--poses", type=int, default=200)
    ap.add_argument("--out", default=None, help="folder for summary.json and the pictures")
    ap.add_argument("--stand_in", action="store_true", help="KeiSim's labels for both (checks the tool)")
    ap.add_argument("--no_walk", action="store_true", help="leave out the walk (fusion.walk with each ground)")
    ap.add_argument("--trace", type=float, default=0.0, metavar="M",
                    help="the walk's every keyframe up to M m of the route: the offset measured, the car's place on "
                         "the map's line (with --out: pictures of the grids where the model's offset goes wrong)")
    ap.add_argument("--wide_see", type=float, default=None, metavar="M",
                    help="also walk with the model's ground of the wide camera only up to M m (its own depth)")
    args = ap.parse_args()
    if (args.town is None) == (args.osm_town is None):
        ap.error("--town or --osm_town")
    from keisim.realworld import OSM_BOXES
    town = GW._town(args.osm_town or args.town, OSM_BOXES[args.osm_town] if args.osm_town else None)
    ep = args.episode if args.episode is not None else (100 if args.osm_town else 9990)
    kind, err = GW.condition_map(args.condition)
    m = nav_map_of(town, kind, err, 0)
    trip, nr, mt = trip_route(town, np.random.default_rng(ep), 800.0 if args.osm_town else 1200.0, nav=m)
    if nr is None:
        sys.exit(f"no route on the map for episode {ep}")
    route = nr.route
    cams = CAMERA_RIGS["wide_narrow"]
    scene = empty_scene(town)
    if args.stand_in:
        kv, ground = stand_in(town, cams)
    else:
        from keipilot.agent import KeiPilotAgent
        from keisim.config import town_config
        from keisim.render.keiview import KeiViewRenderer
        kv = KeiViewRenderer(cams[0], cameras=cams)
        kv.load_town(town) if args.osm_town else kv.load_town(town.seed, town_config("twophase"))
        ground = KeiPilotAgent(args.ckpt).ground
    frame = {}

    def render(pose):
        key = tuple(round(float(v), 6) for v in pose)
        if frame.get("key") != key:
            imgs, deps = kv.render_rig_depth(pose, scene, 0.0, want_rgb=True, want_seg=True)
            bgr = [b for b, _ in imgs]
            truth = [View(c, half_res(s), RY.decode_depth(half_res(d)), 2) for c, (_, s), d in zip(cams, imgs, deps)]
            model = [View(c, s.astype(np.uint8), d, 2) for c, (s, d) in zip(cams, ground(bgr))]
            frame.update(key=key, v=(bgr, truth, model))
        return frame["v"]
    lt = CameraLocalMap(town, lambda p: render(p)[1])
    lm = CameraLocalMap(town, lambda p: render(p)[2])
    lo = OracleLocalMap(town)
    px = Pixels(cams)
    ss = [float(s) for s in route.s_start + args.step * np.arange(args.poses) if s < route.s_end]
    shots = {ss[int(len(ss) * f)] for f in (0.25, 0.5, 0.75)} if len(ss) >= 4 else set()
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    for s in ss:
        xy = route.poly.interp(s)
        pose = (float(xy[0]), float(xy[1]), float(route.poly.heading(s)))
        lo.observe(pose)
        lt.observe(pose)
        lm.observe(pose)
        bgr, truth, model = render(pose)               # (drawn once per pose, also where it is no keyframe)
        px.add(truth, model)
        if args.out and s in shots:
            cv2.imwrite(os.path.join(args.out, f"pose_{int(s - route.s_start):04d}m.png"),
                        picture(bgr, truth, model, [lo.grid(pose), lt.grid(pose), lm.grid(pose)]))
    res = {"town": args.osm_town or args.town, "episode": ep, "condition": args.condition, "poses": len(ss),
           "keyframes": lt.k, "pixels": px.summary()}
    g = grid_compare(lt, lm)
    if g is not None:
        conf, iou0, (dr, dc, iou) = g
        names = [NAMES[k] for k in range(5)]
        res["grid"] = {"cells seen by both": int(conf.sum()),
                       "truth x model (rows: truth)": {names[i]: {names[j]: int(conf[i, j]) for j in range(5)}
                                                       for i in range(5)},
                       "road IoU": round(iou0, 3),
                       "best shift of the model's road (m east, m north)": [dc * lt.R.res, -dr * lt.R.res],
                       "road IoU at the best shift": round(iou, 3)}
    if not args.no_walk:
        maps = {"oracle": None, "truth": CameraLocalMap(town, lambda p: render(p)[1]),
                "model": CameraLocalMap(town, lambda p: render(p)[2])}
        if args.wide_see is not None:
            cut = f"model, wide to {args.wide_see:g} m"
            maps[cut] = CameraLocalMap(town, lambda p: cut_far(render(p)[2], cams, {"wide": args.wide_see}))
        res["walk"], grids = walk_trace(town, nr, mt, maps, upto=args.trace)
        if args.out and args.trace > 0:
            for m_ in trace_shots(res["walk"]["model"]["keyframes"]):
                tiles = [(n, *grids[n][m_]) for n in grids if n != "oracle" and m_ in grids[n]]
                cv2.imwrite(os.path.join(args.out, f"trace_{int(round(m_)):04d}m.png"), trace_picture(tiles))
    print(report(res))
    if args.out:
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
        print("saved", args.out)


def walk_trace(town, nr, mt, maps, seg=50, upto=0.0):
    """fusion.walk of NavRoute nr with each LocalMap of maps (None: the oracle): per seg steps (1 m) the means of tp,
    pts, goal and the offset's error, and what each found; with upto > 0, also each keyframe's measurement up to upto m
    of the route (Tracer: 'keyframes') and its grid (returned apart: {name: {m: (LocalGrid, offset, mask)}})."""
    import keisim.fusion as F
    out, grids = {}, {}
    for name, lm in maps.items():
        tr = Tracer(nr, mt, upto) if upto > 0 else None
        if tr is not None:
            with tr:
                w = F.walk(town, nr, mt, "fused", local_map=lm)
        else:
            w = F.walk(town, nr, mt, "fused", local_map=lm)
        n = len(w["tp"])
        out[name] = {"segments": [{k: round(float(np.mean(w[k][i:i + seg])), 2) for k in ("tp", "pts", "goal", "offset")}
                                  for i in range(0, n, seg)],
                     "found": w["found"], "replans": w["replans"]}
        if tr is not None:
            out[name]["keyframes"], grids[name] = tr.rows, tr.grids
    return out, grids


def trace_shots(rows, off=3.0):
    """The keyframes (m) to draw: where the offset's error first goes over `off` m, the one before, and its worst."""
    err = [float(np.hypot(*r["offset error"])) for r in rows]
    if not rows or max(err) <= off:
        return []
    i = next(k for k, e in enumerate(err) if e > off)
    return sorted({rows[max(0, i - 1)]["m"], rows[i]["m"], rows[int(np.argmax(err))]["m"]})


class Tracer:
    """fusion.walk's keyframes up to `upto` m of the route (--trace), by wrapping fusion.measure_offset and
    FusedGuidance.update while it walks: per keyframe, the measurement's error (less the map's true error at the car),
    its two standard deviations and score, the score of the best offset within 2 m of the true one, the filter's
    offset error after it, and the car's place on the map's line less where it is (m along the line; 'lost' where it
    did not fit). Keeps each keyframe's grid for the pictures."""

    def __init__(self, nr, mt, upto):
        self.route, self.shift, self.upto = nr.route, mt.shift, float(upto)
        self.rows, self.grids, self._cur, self._s_true = [], {}, {}, None

    def __enter__(self):
        import keisim.fusion as F
        self.F, self.m0, self.u0 = F, F.measure_offset, F.FusedGuidance.update
        tr = self

        def meas(grid, mask, prior, P):
            r = tr.m0(grid, mask, prior, P)
            tr._cur.update(grid=grid, mask=mask, meas=r)
            return r

        def update(g, xy, s, yaw=None):
            tr._cur.clear()
            tr.u0(g, xy, s, yaw)
            tr._row(g, xy, s)
        F.measure_offset, F.FusedGuidance.update = meas, update
        return self

    def __exit__(self, *exc):
        self.F.measure_offset, self.F.FusedGuidance.update = self.m0, self.u0
        return False

    def _row(self, g, xy, s):
        m = float(s - self.route.s_start)
        if not self._cur or m > self.upto:
            return
        xy = np.asarray(xy, float)
        true_off = self.shift(xy) if self.shift is not None else np.zeros(2)
        _, L, _, _ = g._plan_line()
        lo = 0.0 if self._s_true is None else max(0.0, self._s_true - 5.0)
        self._s_true, _ = L.project(xy + true_off, lo, min(L.length, lo + 50.0))
        r, grid, mask = self._cur.get("meas"), self._cur["grid"], self._cur["mask"]
        at_truth = self.m0(grid, mask, true_off, np.eye(2) * 0.01)
        rnd = lambda v: [round(float(a), 1) for a in v]                     # noqa: E731
        self.rows.append({
            "m": round(m, 1),
            "measured error": None if r is None else rnd(r[0] - true_off),
            "measured sd": None if r is None else rnd(np.sqrt(np.linalg.eigvalsh(r[1]))),
            "score": None if r is None else round(float(r[2]), 1),
            "score near the truth": None if at_truth is None else round(float(at_truth[2]), 1),
            "offset error": rnd(g.st.offset.x - true_off),
            "place error": round(float(g.s_line - self._s_true), 1),
            "lost": bool(g.lost)})
        self.grids[round(m, 1)] = (grid, g.st.offset.x.copy(), mask)


def trace_picture(entries, scale=2):
    """Grids side by side ([(title, LocalGrid, offset, mask)]), each with the map's roads where the map has them (red
    outline) and moved back by the offset (yellow), the car at the middle (white)."""
    from keisim.fusion import _crop
    tiles = []
    for title, g, off, mask in entries:
        img = draw(g, scale).copy()
        n, res = g.cls.shape[0], g.raster.res
        for o, col in ((np.zeros(2), (40, 40, 230)), (off, (0, 220, 255))):
            mm = _crop(mask, g.r0 + int(round(-o[1] / res)), g.c0 + int(round(o[0] / res)), n, n)
            mm = cv2.resize((mm > 0).astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(mm, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, col, 1)
        cv2.circle(img, (n * scale // 2, n * scale // 2), 3, (255, 255, 255), -1)
        cv2.putText(img, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(img, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    return np.hstack(tiles)


def cut_far(views, cams, see):
    """The views with the labels of camera name -> metres `see` dropped (as not ground) where its depth is farther."""
    from keisim.config import SEM
    out = []
    for c, v in zip(cams, views):
        if c.name in see and v.depth is not None:
            seg = v.seg.copy()
            seg[v.depth > see[c.name]] = SEM["sky"]
            v = View(v.cfg, seg, v.depth, v.step, v.centres)
        out.append(v)
    return out


def report(res):
    """The summary as Markdown tables."""
    cols = ["same %", "other ground %", "hidden %", "true road as road %", "true road as walk %",
            "true road as other %", "true road as hidden %", "model road that is road %", "depth abs rel % (median)",
            "depth bias % (median)", "no surface %", "kept by the height test %"]
    lines = [f"{res['town']} episode {res['episode']} ({res['condition']}): {res['poses']} poses, "
             f"{res['keyframes']} keyframes", "", "| camera | band | ground px | " + " | ".join(cols) + " |",
             "|" + "---|" * (3 + len(cols))]
    for cam, bands in res["pixels"].items():
        for band, v in bands.items():
            lines.append(f"| {cam} | {band} | {v['ground px']} | "
                         + " | ".join("–" if v[c] is None else str(v[c]) for c in cols) + " |")
    g = res.get("grid")
    if g:
        names = list(g["truth x model (rows: truth)"])
        lines += ["", f"grid cells seen by both: {g['cells seen by both']} (rows: truth, columns: model)", "",
                  "| | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
        for a, row in g["truth x model (rows: truth)"].items():
            lines.append(f"| {a} | " + " | ".join(str(row[b]) for b in names) + " |")
        e, n = g["best shift of the model's road (m east, m north)"]
        lines += ["", f"road IoU {g['road IoU']}; shifted by {e:+.1f} m east, {n:+.1f} m north, the model's road fits "
                      f"best (IoU {g['road IoU at the best shift']})"]
    w = res.get("walk")
    if w:
        names = list(w)
        lines += ["", "the walk, per 50 m of the route: tp / pts / goal / offset (m off)", "",
                  "| m | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
        for i in range(max(len(v["segments"]) for v in w.values())):
            cells = []
            for n in names:
                sg = w[n]["segments"]
                cells.append(" / ".join(f"{sg[i][k]:.1f}" for k in ("tp", "pts", "goal", "offset")) if i < len(sg)
                             else "–")
            lines.append(f"| {50 * i} | " + " | ".join(cells) + " |")
        for n in names:
            lines.append(f"{n} found: {w[n]['found']}; replans: {w[n]['replans']}")
        for n in names:
            kf = w[n].get("keyframes")
            if n == "oracle" or not kf:
                continue
            cols = ["measured error", "measured sd", "score", "score near the truth", "offset error", "place error"]
            lines += ["", f"{n}: every keyframe (errors m east, north; sd m; place error m along the map's line, "
                          f"* where it did not fit)", "", "| m | " + " | ".join(cols) + " |",
                      "|" + "---|" * (len(cols) + 1)]
            for r in kf:
                cells = ["–" if r[c] is None else (", ".join(f"{v:.1f}" for v in r[c]) if isinstance(r[c], list)
                                                  else f"{r[c]:.1f}") for c in cols]
                cells[-1] += " *" if r["lost"] else ""
                lines.append(f"| {r['m']:.0f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
