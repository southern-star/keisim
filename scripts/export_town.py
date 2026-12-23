"""Export KeiSim towns to JSON for the KeiView web viewer (web/).

    uv run scripts/export_town.py --town 1000 1001 1002 --out web/towns

Everything stays in KeiSim's frame (metres, +x east, +y north); the viewer maps
(x, y) -> three.js (x - ox, -(y - oy)) with (ox, oy) = "origin". Plain polygons
are rings [[x, y], ...]. Surface regions are shapes {"outer": ring, "holes":
[ring, ...]} obtained by rasterising KeiSim's own road / sidewalk polygons (the
same layering as keisim/render/maptex.py) and tracing the result, so the
viewer gets clean unions (curb lines) without doing polygon booleans in JS.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from keisim.config import TOWN_STYLES, town_config, town_key, town_tag  # noqa: E402
from keisim.geometry import Polyline, box_corners  # noqa: E402
from keisim.roadnet import GUARDRAIL_OFFSET, Raster, Town  # noqa: E402

REGION_RES = 0.1        # m per pixel for the road / sidewalk rasters
REGION_EPS = 0.03       # m, simplification tolerance of traced outlines
LINE_EPS = 0.02         # m, simplification tolerance of centre lines / paint


def r2(a):
    return np.round(np.asarray(a, float), 2).tolist()


def simplify(pts, eps, closed):
    pts = np.asarray(pts, np.float32)
    if len(pts) <= 3:
        return pts
    out = cv2.approxPolyDP(pts.reshape(-1, 1, 2), eps, closed).reshape(-1, 2)
    return out if len(out) >= (3 if closed else 2) else pts


def smooth_ring(ring, k=3):
    """Circular moving average (removes raster staircase, rounds corners by ~k px)."""
    if len(ring) < 2 * k + 3:
        return ring
    pad = np.concatenate([ring[-k:], ring, ring[:k]])
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    return np.stack([np.convolve(pad[:, 0], ker, "valid"), np.convolve(pad[:, 1], ker, "valid")], 1)


def trace_shapes(mask, R: Raster, min_area=1.0):
    """Binary mask -> list of {"outer", "holes"} in world coordinates."""
    contours, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]

    def to_world(c):
        c = c.reshape(-1, 2).astype(np.float64)
        ring = np.stack([R.x0 + (c[:, 0] + 0.5) * R.res, R.y1 - (c[:, 1] + 0.5) * R.res], 1)
        ring = smooth_ring(ring)
        return simplify(ring, REGION_EPS, True)

    shapes = []
    for i, c in enumerate(contours):
        if hier[i][3] != -1:            # a hole; attached to its parent below
            continue
        if cv2.contourArea(c) * R.res * R.res < min_area:
            continue
        holes = []
        j = hier[i][2]
        while j != -1:
            if cv2.contourArea(contours[j]) * R.res * R.res >= min_area:
                holes.append(r2(to_world(contours[j])))
            j = hier[j][0]
        shapes.append({"outer": r2(to_world(c)), "holes": holes})
    return shapes


def surface_masks(town: Town):
    """Road and sidewalk-only masks with the same polygons (and order) as maptex.py."""
    R = Raster(town.bbox, REGION_RES)
    walk = np.zeros((R.H, R.W), np.uint8)
    road = np.zeros((R.H, R.W), np.uint8)
    for rd in town.roads:
        R.fill(walk, town.road_polygon(rd, rd.walk_outer), 1)
        R.fill(road, town.road_polygon(rd, rd.half_width), 1)
    for J in town.junctions:
        R.fill(walk, J.walk_poly, 1)
        R.fill(road, J.road_poly, 1)
    for poly in town.conn_walk_polys:
        R.fill(walk, poly, 1)
    for poly in town.conn_road_polys:
        R.fill(road, poly, 1)
    return R, road, walk & (1 - road)


def road_samples(town: Town):
    """(road, centre-line points, headings, arc lengths) for building_frontage()."""
    return [(rd, rd.center, rd.poly.heading(rd.poly.s), rd.poly.s) for rd in town.roads]


def building_frontage(town: Town, b, samples):
    """Which road a building faces, on which side, and how far back it sits.

    KeiSim places a building at p + n * (walk_outer + setback + depth/2) where
    p = road.interp(sc), yaw = road heading at sc and n the road normal on side
    sgn. Recover (road, sc, sgn, setback) by finding the road sample whose heading
    equals yaw and whose normal line passes through the building centre (plain
    nearest-point projection fails for buildings that overhang a road's end).

    Real towns (Town.from_graph) have buildings deep inside their blocks, far
    from every road: a road sample beyond the road's end, on the line of the
    road, must not win over the nearest road just because the building lies on
    that line (`overhang`), and the lot KeiView draws in front of such a
    building is capped at SETBACK_MAX deep.
    """
    c = np.array([b["x"], b["y"]])
    u = np.array([math.cos(b["yaw"]), math.sin(b["yaw"])])
    v = np.array([-u[1], u[0]])
    half_d = b["w"] / 2
    best = None
    for rd, pts, hs, ss in samples:
        wo = rd.walk_outer
        rel = c - pts
        along = rel @ u                                 # 0 where the normal line hits the building centre
        lat = rel @ v
        mis = np.abs(np.sin(hs - b["yaw"]))
        setback = np.abs(lat) - half_d - wo
        overhang = np.clip(np.abs(along) - max(1.0, b["l"] / 2), 0, None)   # past a road's end by more than half the box
        score = (np.abs(along) + 20.0 * overhang + 50.0 * mis
                 + 5.0 * np.clip(0.5 - setback, 0, None) + 5.0 * np.clip(setback - 5.0, 0, None))
        i = int(np.argmin(score))
        if best is None or score[i] < best[0]:
            best = (float(score[i]), rd.id, float(ss[i] + along[i]), float(lat[i]), float(setback[i]))
    _, rid, s, lat, setback = best
    return {"road": rid, "s": round(s, 2), "side": 1 if lat > 0 else -1,   # +1 = left of the road direction a->b
            "setback": round(min(setback, SETBACK_MAX), 2)}


SETBACK_MAX = 8.0       # m, the deepest front lot KeiView draws (real blocks have buildings far from any road)

# KeiView lots stay off the road, the sidewalks and the guardrails. A KeiSim building's lot runs `setback` m in front of
# its box with a straight front line: on the inside of a curve (or beside a junction) its corners reached onto the
# road, up to 1.7 m on the curve test course and 5 m in osm_sapporo. The lot is cut back instead (clear_setback), and
# an extra parcel that would reach onto them is not placed.
LOT_CLEAR_TOL = 0.15    # m behind a lot's front line where it may touch the road / sidewalk edge (raster pixels)
LOT_CLEAR_MARGIN = 0.1  # m kept clear when a lot is cut back
GUARDRAIL_CLEAR = 0.35  # m each side of a guardrail line no lot covers (posts 0.05 m, the beam 0.06 m inside)


def occupied_mask(town: Town, R: Raster, road, walk):
    """Road surface, sidewalks and a strip along every guardrail: where no KeiView lot may be (REGION_RES raster)."""
    occ = road | walk
    for gr in getattr(town, "guardrails", ()):
        p = np.asarray(gr["pts"])
        for a, b in zip(p[:-1], p[1:]):
            c, d = (a + b) / 2, b - a
            R.fill(occ, box_corners(c[0], c[1], math.atan2(d[1], d[0]), float(np.hypot(*d)) + 2 * GUARDRAIL_CLEAR,
                                    2 * GUARDRAIL_CLEAR), 1)
    return occ


def lot_overlap_depth(R: Raster, occ, corners, front, n_in):
    """How far behind its front line (through `front`, `n_in` the unit normal into the lot) the polygon covers `occ`,
    beyond the first LOT_CLEAR_TOL m: 0.0 when it is clear."""
    px = R.to_px(corners)
    c0, r0 = max(int(np.floor(px[:, 0].min())) - 1, 0), max(int(np.floor(px[:, 1].min())) - 1, 0)
    c1, r1 = min(int(np.ceil(px[:, 0].max())) + 2, R.W), min(int(np.ceil(px[:, 1].max())) + 2, R.H)
    if c1 <= c0 or r1 <= r0:
        return 0.0
    m = np.zeros((r1 - r0, c1 - c0), np.uint8)
    cv2.fillPoly(m, [np.round((px - [c0, r0]) * 8.0).astype(np.int32).reshape(-1, 1, 2)], 1, lineType=cv2.LINE_8, shift=3)
    rr, cc = np.nonzero(m & occ[r0:r1, c0:c1])
    if not len(rr):
        return 0.0
    depth = (R.x0 + (cc + c0 + 0.5) * R.res - front[0]) * n_in[0] + (R.y1 - (rr + r0 + 0.5) * R.res - front[1]) * n_in[1]
    depth = depth[depth > LOT_CLEAR_TOL]
    return float(depth.max()) if len(depth) else 0.0


def clear_setback(R: Raster, occ, b):
    """The setback of a KeiSim building's lot (its depth in front of the box), cut back so that the lot covers no road,
    sidewalk or guardrail (KeiSim keeps the box itself 0.8 m off its road)."""
    s = b["setback"]
    if s < 0.05:
        return s
    n = np.array([-math.sin(b["yaw"]) * b["side"], math.cos(b["yaw"]) * b["side"]])     # road -> building
    c = np.array([b["x"], b["y"]])
    mid = c - n * (b["w"] / 2 + s / 2)
    depth = lot_overlap_depth(R, occ, box_corners(mid[0], mid[1], b["yaw"], b["l"], s), c - n * (b["w"] / 2 + s), n)
    return s if depth <= 0.0 else round(max(0.0, s - depth - LOT_CLEAR_MARGIN), 2)


PARCEL_RES = 0.5        # m per pixel for the free-space raster used to place parcels


class FreeSpace:
    """Occupancy raster for placing KeiView's extra parcels (off-road only; KeiSim is untouched)."""

    def __init__(self, town: Town):
        R = Raster(town.bbox, PARCEL_RES)
        self.R, self.town = R, town
        self.blocked = np.zeros((R.H, R.W), np.uint8)
        for rd in town.roads:
            R.fill(self.blocked, town.road_polygon(rd, rd.walk_outer + 0.35), 1)
        for J in town.junctions:
            c = J.pos
            R.fill(self.blocked, (J.walk_poly - c) * 1.12 + c, 1)
        for poly in town.conn_walk_polys:
            R.fill(self.blocked, poly, 1)
        for sh in town.signal_heads:
            p = sh["pole"]
            R.fill(self.blocked, box_corners(p[0], p[1], 0.0, 2.0, 2.0), 1)

    def rect(self, cx, cy, yaw, l, w):
        return box_corners(cx, cy, yaw, l, w)

    def _roi(self, corners, pad=1):
        px = self.R.to_px(corners)
        c0 = max(int(np.floor(px[:, 0].min())) - pad, 0)
        r0 = max(int(np.floor(px[:, 1].min())) - pad, 0)
        c1 = min(int(np.ceil(px[:, 0].max())) + pad, self.R.W)
        r1 = min(int(np.ceil(px[:, 1].max())) + pad, self.R.H)
        return c0, r0, c1, r1

    def free(self, corners, outside=None):
        """True if the polygon covers no blocked pixel (nor any pixel of the optional `outside` mask)."""
        c0, r0, c1, r1 = self._roi(corners)
        if c1 - c0 < 2 or r1 - r0 < 2:
            return False
        px = self.R.to_px(corners)
        if px[:, 0].min() < 0 or px[:, 1].min() < 0 or px[:, 0].max() > self.R.W or px[:, 1].max() > self.R.H:
            return False
        m = np.zeros((r1 - r0, c1 - c0), np.uint8)
        q = np.round((px - [c0, r0]) * 8.0).astype(np.int32)
        cv2.fillPoly(m, [q.reshape(-1, 1, 2)], 1, lineType=cv2.LINE_8, shift=3)
        occ = self.blocked[r0:r1, c0:c1]
        if outside is not None:
            occ = occ | outside[r0:r1, c0:c1]
        return not np.any(m & occ)

    def mark(self, corners):
        self.R.fill(self.blocked, corners, 1)


def make_parcels(town: Town, buildings, occ=None):
    """Extra parcels around KeiSim's buildings so the town reads as a dense Japanese suburb.

    row 1: street-frontage gaps between KeiSim buildings; row 2: lots behind the frontage row;
    row 3: whatever block interior is left (fields, vacant lots, small parks). Each parcel is a
    lot {fx, fy (frontage centre), face (heading toward its road), w (width), d (depth), kind}.
    occ: (Raster, occupied_mask): a parcel that would cover the road, a sidewalk or a guardrail is not placed; the
    frontage row starts behind a road's guardrail.
    """
    rng = np.random.default_rng(town.seed * 7919 + 17)
    fs = FreeSpace(town)
    for b in buildings:                      # KeiSim lots: from the sidewalk edge to the back of the box
        nx, ny = -math.sin(b["yaw"]) * b["side"], math.cos(b["yaw"]) * b["side"]
        cx, cy = b["x"] - nx * b["setback"] / 2, b["y"] - ny * b["setback"] / 2
        fs.mark(fs.rect(cx, cy, b["yaw"], b["l"] + 0.8, b["w"] + b["setback"] + 0.8))
    parcels = []

    def kind_for(row):
        r = rng.random()
        if row == 1:
            return "house" if r < 0.62 else "parking" if r < 0.76 else "field" if r < 0.9 else "vacant"
        if row == 2:
            return "house" if r < 0.5 else "field" if r < 0.8 else "parking" if r < 0.88 else "vacant"
        return "field" if r < 0.55 else "vacant" if r < 0.75 else "park" if r < 0.87 else "house"

    def add(center, yaw, l, d, n, row, outside=None):
        # test a slightly shrunk rectangle: boundary pixels of neighbours (0.5 m raster) may touch
        if not fs.free(fs.rect(center[0], center[1], yaw, l - 1.0, d - 1.0), outside):
            return False
        if occ is not None and lot_overlap_depth(occ[0], occ[1], fs.rect(center[0], center[1], yaw, l, d),
                                                 center - n * (d / 2), n) > 0.0:
            return False
        fs.mark(fs.rect(center[0], center[1], yaw, l + 0.6, d + 0.6))
        front = center - n * (d / 2)
        face = math.atan2(-n[1], -n[0])
        parcels.append({"fx": round(float(front[0]), 2), "fy": round(float(front[1]), 2), "face": round(face, 4),
                        "w": round(float(l), 2), "d": round(float(d), 2), "row": row, "kind": kind_for(row)})
        return True

    # rows 1 and 2 along every road side (same walk as KeiSim's own building placement)
    for row, (off0, off1) in ((1, (0.4, 0.4)), (2, (14.5, 17.5))):
        for rd in town.roads:
            wo = rd.walk_outer
            for sgn in (1.0, -1.0):
                guard = ("left" if sgn > 0 else "right") in rd.spec.guard_sides
                behind = GUARDRAIL_OFFSET + GUARDRAIL_CLEAR + LOT_CLEAR_MARGIN if guard else 0.0
                s = float(rng.uniform(0.5, 3.0))
                while s < rd.length - 3.0:
                    w = float(rng.uniform(8.5, 12.5))
                    d = float(rng.uniform(11.0, 14.0))
                    sc = min(s + w / 2, rd.length)
                    p = rd.poly.interp(sc)
                    h = float(rd.poly.heading(sc))
                    n = np.array([-math.sin(h), math.cos(h)]) * sgn
                    off = float(rng.uniform(off0, off1)) + behind
                    if add(p + n * (wo + off + d / 2), h, w, d, n, row):
                        s += w + float(rng.uniform(0.3, 1.0))
                    else:
                        s += 1.5
    # row 3: fill the remaining interior of every block with a grid aligned to the block (towns with parcel_reach:
    # only that far from a road; keisim/curve_course.py, whose one road leaves a 1 km "block" around it)
    free = (1 - fs.blocked).astype(np.uint8)
    reach = getattr(town, "parcel_reach", None)
    if reach:
        near = np.zeros_like(free)
        for rd in town.roads:
            fs.R.fill(near, town.road_polygon(rd, rd.walk_outer + reach), 1)
        free &= near
    n_lab, labels, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    for k in range(1, n_lab):
        if st[k, cv2.CC_STAT_AREA] * PARCEL_RES ** 2 < 150:
            continue
        outside = (labels != k).astype(np.uint8)
        ys, xs = np.nonzero(labels == k)
        pts = np.stack([xs, ys], 1).astype(np.float32)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
        th = -math.radians(ang)                      # pixel rows grow southwards -> flip the angle
        u = np.array([math.cos(th), math.sin(th)])
        v = np.array([-u[1], u[0]])
        cw = np.array([fs.R.x0 + (cx + 0.5) * PARCEL_RES, fs.R.y1 - (cy + 0.5) * PARCEL_RES])
        half = max(rw, rh) * PARCEL_RES / 2 + 10
        dstep = float(rng.uniform(13.0, 17.0))
        for a in np.arange(-half, half, dstep):
            b0 = -half
            while b0 < half:
                w = float(rng.uniform(10.0, 18.0))
                c = cw + u * (b0 + w / 2) + v * (a + dstep / 2)
                if add(c, math.atan2(u[1], u[0]), w, dstep - 0.8, v, 3, outside):
                    b0 += w + 0.6
                else:
                    b0 += 2.0
    return parcels


def export(seed: int, town_cfg=None, walk: bool = False) -> dict:
    return export_town(Town(seed, town_cfg), walk=walk)


def export_town(town: Town, walk: bool = False) -> dict:
    """The keisim-town JSON of any Town (procedural, or Town.from_graph: scripts/import_osm.py)."""
    seed, cfg = town.seed, town.cfg
    x0, y0, x1, y1 = town.bbox
    origin = [round((x0 + x1) / 2, 1), round((y0 + y1) / 2, 1)]
    R, road_mask, walk_mask = surface_masks(town)

    roads = [{"id": rd.id, "a": rd.a, "b": rd.b, "length": round(rd.length, 2),
              "center": r2(simplify(rd.center, LINE_EPS, False))} for rd in town.roads]
    scenic = getattr(town, "scenic", None)
    if scenic:  # Keep the spline samples for the terrain, shoulders and tracking camera, even on straights.
        roads[0]["center"] = np.round(town.roads[0].center, 4).tolist()
    mixed = cfg.road_types != "uniform"
    if mixed:                    # road types: each road's cross-section (uniform towns: "cfg" below)
        for d, rd in zip(roads, town.roads):
            rs = rd.spec
            d.update({"kind": rs.kind, "lane_width": rs.lane_width, "shoulder": rs.shoulder, "sidewalk": rs.sidewalk,
                      "half_width": rs.half_width, "walk_outer": rs.walk_outer,
                      "speed_limit": round(rs.speed_limit, 4), "center_line": rs.center, "edge_line": rs.edge,
                      **({"oneway": True} if rs.oneway else {}),     # one lane on the centre line, a -> b
                      **({"lanes": rs.lanes} if rs.lanes > 1 else {}),     # lanes per direction (片側2車線)
                      # ガードレール (curve courses): the sides with one anywhere along the road (poles stand behind)
                      **({"guardrail": "both" if len(rs.guard_sides) == 2 else next(iter(rs.guard_sides))}
                         if rs.guard_sides else {}),
                      **({"guardrail_beam": list(rs.guardrail_beam)} if rs.guardrail_beam else {})})
    junctions = [{"id": J.id, "pos": r2(J.pos), "radius": round(J.radius, 2), "arms": len(J.arms),
                  "signalized": bool(J.signalized), "phases": J.phases, "green": round(J.green, 9),
                  "yellow": J.yellow, "allred": J.allred, "offset": round(J.offset, 9),
                  **({"arrow": J.arrow} if J.arrow else {})}           # right-arrow s (TownConfig.right_arrow)
                 for J in town.junctions]
    signals = [{"junction": sh["junction"], "phase": sh["phase"], "head": r2(sh["head"]),
                "pole": r2(sh["pole"]), "yaw": round(float(sh["yaw"]), 4), "z": sh["z"],
                **({"arrow": True} if sh.get("arrow") else {})}         # the head has a right arrow under it
               for sh in town.signal_heads]
    stop_signs = [{"lane": sp["lane"], "pole": r2(sp["pole"]), "yaw": round(float(sp["yaw"]), 4), "z": sp["z"]}
                  for sp in town.stop_sign_posts]
    buildings, samples = [], road_samples(town)
    for b in town.buildings:
        d = {"x": round(b["x"], 2), "y": round(b["y"], 2), "yaw": round(float(b["yaw"]), 4),
             "l": round(b["l"], 2), "w": round(b["w"], 2), "h": round(b["h"], 2)}
        d.update(building_frontage(town, b, samples))
        buildings.append(d)
    occ = occupied_mask(town, R, road_mask, walk_mask)
    for d in buildings:
        d["setback"] = clear_setback(R, occ, d)
    trees = [{"x": round(t["x"], 2), "y": round(t["y"], 2), "trunk_h": round(t["trunk_h"], 2),
              "r": round(t["r"], 2), "ch": round(t["ch"], 2)} for t in town.trees]
    return {
        "format": "keisim-town", "version": 1, "seed": seed, "style": town_tag(cfg), "summary": town.summary(),
        **({"name": town.name} if town.name != str(seed) else {}),
        "origin": origin, "bbox": r2(town.bbox),
        "cfg": {"lane_width": cfg.lane_width, "shoulder": cfg.shoulder, "sidewalk_width": cfg.sidewalk_width,
                "road_half_width": cfg.road_half_width, "walk_outer": cfg.walk_outer,
                "left_hand_traffic": cfg.left_hand_traffic, "speed_limit": cfg.speed_limit,
                "signal_mode": cfg.signal_mode, "stop_line_setback": cfg.stop_line_setback},
        "surfaces": {"road": trace_shapes(road_mask, R), "sidewalk": trace_shapes(walk_mask, R)},
        "markings": [r2(simplify(p, LINE_EPS, True)) for p in town.markings],
        "crosswalks": [r2(simplify(p, LINE_EPS, True)) for p in town.crosswalks],
        "roads": roads, "junctions": junctions, "signals": signals, **({"stop_signs": stop_signs} if stop_signs else {}),
        "buildings": buildings, "trees": trees,
        # no KeiView lots for towns that ask for none (curve courses without buildings)
        "parcels": make_parcels(town, buildings, (R, occ)) if getattr(town, "extra_lots", True) else [],
        **({"scenic": scenic} if scenic else {}),
        **({"far_town": False} if scenic or getattr(town, "parcel_reach", None) else {}),   # no far-town ring (curve courses)
        **({"markings_yellow": [r2(simplify(p, LINE_EPS, True)) for p in town.markings_yellow]} if mixed else {}),
        **real_town_fields(town),
        **({"lane_graph": g} if (g := lane_graph(town)) is not None else {}),
        # ガードレール (Town.guardrails): side +1 = left of the road's a -> b
        **({"guardrails": [{"road": gr["road"], "side": int(gr["side"]), "pts": r2(simplify(gr["pts"], LINE_EPS, False)),
                            **({"beam": [round(float(v), 3) for v in gr["beam"]]} if "beam" in gr else {})}
                           for gr in town.guardrails]} if town.guardrails else {}),
        # the pedestrians' paths and zebras for the browser demo (web/src/pedestrians.js): on request only, so the
        # towns exported so far (web/towns, KeiView's own exports) stay byte for byte as they are
        **({"walk": w} if walk and (w := walk_data(town)) is not None else {}),
    }


def walk_data(town: Town):
    """Where people walk, for the browser demo (--walk): Town.walkways ({road, side, pts, lat, in_road: on the road
    surface, a 路側帯}), Town.ped_crossings ({junction,
    phase: the signal phase that is its pedestrian green (2 at a scramble: the people's own), pts: the two kerb points,
    width, ww: the walkway at each kerb, ww_s: the zebra's s on that walkway's exported pts, away: the walking direction there that leaves the
    junction, diagonal; unsignalized with junction -1 and phase -1 for a zebra without signals, Town.zebras, which the
    browser demo's people do not use yet}) and, for towns with a lane graph, Town.lane_crossings as [lane (lane_graph id), crossing,
    s0, s1, u0, u1]: the lane's stretch over a zebra and the stretch of the zebra (from pts[0]) its car covers.
    None for towns where nobody walks (no walkway)."""
    if not town.walkways:
        return None
    polys = [Polyline(np.array(r2(simplify(w["poly"].pts, LINE_EPS, False)))) for w in town.walkways]
    # a zebra's s on the simplified, rounded path (a few cm off the one on Town.walkways' own)
    ww_s = lambda c, k: polys[c["ww"][k]].project(town.walkways[c["ww"][k]]["poly"].interp1(c["ww_s"][k]))[0]
    out = {"walkways": [{"road": int(w["road"]), "side": int(w["side"]), "pts": r2(p.pts),
                         "lat": round(float(w.get("lat", 1.0)), 3), **({"in_road": True} if w.get("in_road") else {})}
                        for w, p in zip(town.walkways, polys)],
           "crossings": [{"junction": int(c["junction"]), "phase": int(c["phase"]), "pts": r2(np.array(c["pts"])),
                          "width": round(float(c["width"]), 3), "ww": [int(v) for v in c["ww"]],
                          "ww_s": [round(float(ww_s(c, k)), 3) for k in (0, 1)], "away": [int(v) for v in c["away"]],
                          **({"diagonal": True} if c.get("diagonal") else {}),
                          **({"unsignalized": True} if c.get("unsignalized") else {})} for c in town.ped_crossings]}
    if town.ramps or any(rd.spec.lanes > 1 for rd in town.roads):          # as lane_graph: its lane ids
        lid = {l.id: i for i, l in enumerate(l for l in town.lanes if l.kind in ("road", "ramp", "pocket"))}
        out["lane_crossings"] = [[lid[k], int(ci), round(float(s0), 3), round(float(s1), 3), round(float(u0), 3),
                                  round(float(u1), 3)]
                                 for k, lst in sorted(town.lane_crossings.items()) if k in lid
                                 for ci, s0, s1, u0, u1 in lst]
    return out


def lane_graph(town: Town):
    """KeiSim's own lanes for the browser demo (web/src/lanes.js), for towns with 片側2車線 roads or ramps, whose
    lanes the demo does not rebuild itself: the road and ramp lanes ({id, kind, road, from / to junction, index (0 =
    kerb lane), n (lanes of its direction), sib (siblings), width, speed, signal phase, 止まれ line (stop_sign), pts,
    links: [[lane, lo, hi, lo there, scale (null: siblings)]], ramps: junction and turn}), the junction connectors
    ({from, to, junction, turn, speed, pts, yields: [[connector, s here, s there]] (a fourth element 1: Lane.only_inside),
    wait: Lane.wait_s, entry: as yields, Lane.entry_yields}) and the lanes trucks may use (Town.truck_lanes). Ids are positions in these lists. None for other towns."""
    if not (getattr(town, "scenic", None) or town.ramps or any(rd.spec.lanes > 1 for rd in town.roads)):
        return None
    own = [l for l in town.lanes if l.kind in ("road", "ramp", "pocket")]
    conns = [l for l in town.lanes if l.kind == "conn"]
    lid = {l.id: i for i, l in enumerate(own)}
    cid = {l.id: i for i, l in enumerate(conns)}
    lanes = []
    for l in own:
        d = {"id": lid[l.id], "kind": l.kind, "road": int(l.road), "from": int(l.start_junction),
             "to": int(l.end_junction), "index": int(l.lane_index), "n": int(l.nlanes),
             "sib": [lid[s] for s in l.siblings], "width": round(float(l.width), 3),
             "speed": round(float(l.speed_limit), 4), "pts": r2(simplify(l.pts, LINE_EPS, False)),
             "links": [[lid[b], round(float(lk[0]), 3), round(float(lk[1]), 3), round(float(lk[2]), 3),
                        None if lk[3] is None else round(float(lk[3]), 6)] for b, lk in l.links.items()]}
        if l.signal is not None:
            d["signal"] = int(l.signal[1])
        if l.stop_sign_s is not None:
            d["stop_sign"] = round(float(l.stop_sign_s), 3)
        if l.kind == "ramp":
            d.update({"junction": int(l.junction), "turn": l.turn, "from": -1, "to": -1})
        lanes.append(d)
    out = []
    for c in conns:
        d = {"from": lid[c.pred[0]], "to": lid[c.succ[0]], "junction": int(c.junction), "turn": c.turn,
             "speed": round(float(c.speed_limit), 4), "pts": r2(simplify(c.pts, LINE_EPS, False))}
        if c.yields:
            d["yields"] = [[cid[b], round(float(h), 3), round(float(t), 3)] + ([1] if b in c.only_inside else [])
                           for b, h, t in c.yields]
            if c.entry_yields:
                d["entry"] = [[cid[b], round(float(h), 3), round(float(t), 3)] for b, h, t in c.entry_yields]
            d["wait"] = round(float(c.wait_s), 3)
        out.append(d)
    g = {"lanes": lanes, "conns": out}
    if town.truck_lanes:
        g["truck_lanes"] = sorted(lid[x] for x in town.truck_lanes)
    return g


def real_town_fields(town: Town) -> dict:
    """Fields of a town from a road graph (keisim/realworld.py): the traffic rules the browser demo mirrors
    (web/src/traffic.js) and, for OpenStreetMap towns, the source box and the ODbL attribution."""
    out = {}
    if getattr(town, "max_vehicle_dims", None):
        out["max_vehicle_dims"] = [round(float(v), 2) for v in town.max_vehicle_dims]
    if getattr(town, "mirrored_turn_yield", False):
        out["mirrored_turn_yield"] = True
        if not town.cfg.side_left_waits:
            out["side_left_waits"] = False
    osm = getattr(town, "osm", None)
    if osm:
        out["source"] = {"osm_bbox": [round(float(v), 6) for v in osm["bbox"]]} if osm.get("bbox") else {"osm": True}
        out["attribution"] = "Map data \u00a9 OpenStreetMap contributors (ODbL)"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--town", type=int, nargs="+", default=[1000])
    ap.add_argument("--out", default="web/towns")
    ap.add_argument("--style", default="classic", choices=list(TOWN_STYLES), help="town style (keisim/config.py)")
    ap.add_argument("--walk", action="store_true",
                    help="also the pedestrians' paths and zebras (\"walk\", for the browser demo's pedestrians)")
    courses = ap.add_mutually_exclusive_group()
    courses.add_argument("--scenic", nargs="*", metavar="THEME",
                         help="export scenic roads (keisim/scenic.py, no themes: all)")
    courses.add_argument("--curve", nargs="*", default=None, metavar="VARIANT",
                    help="export curve test courses instead (keisim/curve_course.py: VARIANT_NAMES; no names: all of "
                         "them) as town_curve_<variant>_<version>.json")
    courses.add_argument("--bypass", action="store_true",
                         help="export the suburban bypass of KeiSim Next (keisim/bypass.py)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.bypass:
        from keisim.bypass import VERSION, bypass_town
        jobs = [(f"bypass_{VERSION}", lambda: export_town(bypass_town(), walk=args.walk))]
    elif args.scenic is not None:
        from keisim.scenic import DRIVES, VERSION, scenic_town
        jobs = [(f"scenic_{v}_{VERSION}", lambda v=v: export_town(scenic_town(v), walk=args.walk))
                for v in args.scenic or DRIVES]
    elif args.curve is not None:
        from keisim.curve_course import VARIANT_NAMES, curve_town
        jobs = []
        for v in args.curve or VARIANT_NAMES:
            town = curve_town(v)
            jobs.append((town.name, lambda town=town: export_town(town, walk=args.walk)))
    else:
        jobs = [(town_key(seed, town_config(args.style)), lambda seed=seed: export(seed, town_config(args.style), walk=args.walk))
                for seed in args.town]
    for key, make in jobs:
        data = make()
        path = os.path.join(args.out, f"town_{key}.json")
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"))
        print(f"{path}  {os.path.getsize(path) / 1024:.0f} KB  {data['summary']}")


if __name__ == "__main__":
    main()
