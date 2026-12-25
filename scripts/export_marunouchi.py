#!/usr/bin/env python3
"""丸の内 (Chiyoda, Tokyo): the wide streets before 東京駅 for KeiSim Next (web/next, ?place=marunouchi).

    uv run scripts/export_marunouchi.py       # -> web/towns/town_marunouchi_v1.json and web/towns/marunouchi_v1.bin

大名小路, 永代通り, 内堀通り along the moats of the palace and 行幸通り, whose two carriageways are streets of their own, one way
each, 50 m apart. Which street goes where, in which direction, the lawns and the trees are OpenStreetMap's
(data/osm/osm_marunouchi.json). What is measured is PLATEAU's, the 3D city model of the Ministry of Land, Infrastructure,
Transport and Tourism (千代田区 2025, CityGML), read as scripts/export_ginza.py reads it: carriageways, sidewalks, islands, the
middle of every street, the buildings and the roofs of the station. The eight files (bldg and tran of the meshes 53394610, 11,
20 and 21, 68 MB) are fetched once into --cache and not kept in git. No textures and no names of buildings are taken. The model
has no surface for 内堀通り south of 和田倉噴水公園 and for 行幸通り west of 日比谷通り: those are drawn along the lines of the map, as
wide as the streets are further on. What the houses look like is told by a survey of driving videos
(scripts/marunouchi_survey.py), which says too what is made up.

Map data (c) OpenStreetMap contributors, ODbL 1.0. Buildings and road surfaces: 国土交通省 PLATEAU（3D都市モデル 東京都千代田区 2025年度）を加工して作成.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from keisim.realworld import town_config  # noqa: E402
from keisim.roadnet import Raster, RoadSpec, Town  # noqa: E402
from scripts import export_ginza as G  # noqa: E402
from scripts import marunouchi_survey as V  # noqa: E402
from scripts.export_akasaka import Line, arc, middle, strip  # noqa: E402
from scripts.export_town import export_town, r2, trace_shapes  # noqa: E402

VERSION, SEED = "v1", 8311
G.ORIGIN = (35.6825, 139.7630)        # latitude, longitude of the plan's (0, 0)
G.BOX = BOX = (-365.0, -245.0, 345.0, 455.0)  # west, south, east, north [m]: what is drawn in full
G.PLATEAU = ("https://assets.cms.plateau.reearth.io/assets/5d/dc07c5-ace7-465a-9c99-53f6d78f6164/"
             "13101_chiyoda-ku_pref_2025_citygml_1_op/udx/")
SHEETS = ("53394610", "53394611", "53394620", "53394621")
RES, KMH = G.RES, 1 / 3.6

# The streets: the ways of the map one after another (two lists: the two carriageways, whose middle is taken), in the direction
# they are driven here, and how far they go on beyond their outermost junctions (m; 0: they end there).
STREETS = {
    "daimyo": (([257233098, 389357542, 286703474, 1419636448, 287006577, 59262032, 59262033, 23578870],), 100, 130),
    "eitai": (([974064479, 286703486, 1063070441, 92403812], [21957625, 657589863, 92403864, 647930457]), 92, 0),
    "uchibori": (([23261468, 145405915, 647930456, 691015446], [145405910, 538982923]), 72, 120),
    "east": (([691015447, 342448077],), 0, 0),
    "west": (([145405919, 239796983],), 0, 0),
    "hibiya": (([23579065, 657589859, 958539573, 152413934], [27085151, 1063070442, 958539572, 254711100]), 125, 115),
    "first": (([145405917, 59262030],), 0, 56),
    "naka": (([1513898276, 145405913],), 0, 0)}
NODES = {"A": ("daimyo", "eitai"), "N": ("naka", "eitai"), "B": ("hibiya", "eitai"), "C": ("uchibori", "eitai"),
         "D": ("uchibori", "east"), "D2": ("uchibori", "west"), "E": ("hibiya", "east"), "E2": ("hibiya", "west"),
         "M": ("naka", "east"), "F": ("daimyo", "east"), "F2": ("daimyo", "west"), "I": ("daimyo", "first"),
         "J": ("hibiya", "first"), "K": ("naka", "first")}
DARK = {"K"}                          # no lights there
CURL = {"east": (2, 0), "west": (0, 5)}      # points at the ends of a line that only turn into the next street
TWINS = (("D", "D2"), ("E", "E2"), ("F", "F2"))      # the junctions of the two carriageways of 行幸通り change together
UNMEASURED = (-88.0, 78.0)            # west of this x and south of this y there is no road surface in the 3D city model
WIDTH = {"uchibori": 26.0, "east": 13.0, "west": 12.0}      # m: what is taken there


def read_roads(path):
    return G.read_roads(path)         # (named here, so that the worker processes have this file's BOX and ORIGIN)


def read_buildings(path):
    return G.read_buildings(path)


# ---------------------------------------------------------------------- the streets
def chain(by, ways):
    """The nodes of ways that follow one another, whichever way round each of them is drawn; in the order of the list."""
    n = list(by[ways[0]]["nodes"])
    if len(ways) > 1 and n[0] in (by[ways[1]]["nodes"][0], by[ways[1]]["nodes"][-1]):
        n = n[::-1]
    for w in ways[1:]:
        q = list(by[w]["nodes"])
        if q[-1] == n[-1]:
            q = q[::-1]
        n += q[1:] if q[0] == n[-1] else q
    return n


def lines_of(osm):
    by = {e["id"]: e for e in osm["elements"]}
    out = {}
    for k, (parts, _, _) in STREETS.items():
        p = [np.array([G.xy(by[i]["lat"], by[i]["lon"]) for i in chain(by, w)], float) for w in parts]
        if len(p) == 2:               # half way between the two carriageways
            a, b = Line(p[0]), Line(p[1])
            S = np.arange(0, a.L, 4.0)
            Q, T = a.at(S), b.at(np.arange(0, b.L, 0.5))
            j = ((Q[:, None] - T[None]) ** 2).sum(2).argmin(1)
            ok = np.hypot(*(Q - T[j]).T) < 45
            q = ((Q + T[j]) / 2)[ok]
            h = np.hanning(9)
            q = np.stack([np.convolve(np.pad(q[:, i], 4, mode="reflect", reflect_type="odd"), h / h.sum(), "valid") for i in (0, 1)], 1)
        else:
            i, j = CURL.get(k, (0, 0))
            q = p[0][i:len(p[0]) - j]
        e = [(q[0] - q[1]) / math.dist(q[0], q[1]) * 40 + q[0], (q[-1] - q[-2]) / math.dist(q[-1], q[-2]) * 40 + q[-1]]
        out[k] = Line(np.array([e[0], *q, e[1]]))
    return out


def network(osm, road):
    """Junction centres, and the blocks of the streets between them (a -> b in the direction the street is listed)."""
    line = lines_of(osm)
    on = {k: [] for k in STREETS}
    for n, (p, q) in NODES.items():
        for a, b in ((p, q), (q, p)):
            on[a].append((G.cross(line[a].p, line[b].p)[0], n))
    blocks, foot = [], {}
    x1, y1 = UNMEASURED
    for k, (_, before, after) in STREETS.items():
        ends = sorted(on[k])
        if before:
            ends = [(ends[0][0] - before, (k, "from")), *ends]
        if after:
            ends = [*ends, (min(ends[-1][0] + after, line[k].L - 40), (k, "to"))]
        for (s0, a), (s1, b) in zip(ends, ends[1:]):
            p = line[k].at(np.arange(s0, s1 + 0.01, 1.0))
            blind = k in WIDTH and ((p[:, 0] < x1) & (p[:, 1] < y1)).mean() > 0.6
            u = (p[-1] - p[0]) / math.dist(p[0], p[-1])
            bent = np.abs((p - p[0]) @ np.array([-u[1], u[0]])).max() > 2.5
            c = v = w = None
            if s1 - s0 < 52:          # between the two carriageways of 行幸通り: straight from one to the other
                pass
            elif blind:
                c, v, w = p[len(p) // 2], u, WIDTH[k]
            elif bent:                # measured metre by metre
                p, w = middle(road, line[k], s0, s1, 22.0)
            else:
                c, v, w = G.middle(road, p[0], p[-1])
            blocks.append({"street": k, "a": a, "b": b, "p": p, "c": c, "v": v, "w": w})
            if w is None:
                continue
            for i, n in ((0, a), (-1, b)):
                if c is not None:
                    foot.setdefault(n, []).append((c, v))
                    continue
                j, m = min(26, len(p) // 3), min(60, len(p) // 2)
                q = p[m] - p[j] if i == 0 else p[-1 - j] - p[-1 - m]
                foot.setdefault(n, []).append((p[j if i == 0 else -1 - j], q / math.hypot(*q)))
    nodes = {}
    for i, f in foot.items():         # the point nearest to the middle lines that meet there
        if len(f) == 1:
            b = next(b for b in blocks if i in (b["a"], b["b"]))
            q = b["p"][0 if b["a"] == i else -1]
            nodes[i] = q if b["c"] is None else b["c"] + b["v"] * (b["v"] @ (q - b["c"]))
            continue
        A, y = np.zeros((2, 2)), np.zeros(2)
        for c, v in f:
            q = np.eye(2) - np.outer(v, v)
            A, y = A + q, y + q @ c
        nodes[i] = np.linalg.solve(A, y)
    for b in blocks:
        n0, n1 = nodes[b["a"]], nodes[b["b"]]
        if b["w"] is None:            # as wide as the street is beside it
            b["w"] = min(q["w"] for q in blocks if q["street"] == b["street"] and q["w"] and {q["a"], q["b"]} & {b["a"], b["b"]})
            b["pts"] = np.array([n0, n1])
        elif b["c"] is not None:      # on the middle line, but for the last metres inside the junctions
            on2 = [b["c"] + b["v"] * (b["v"] @ (n + d - b["c"])) for n, d in ((n0, b["v"] * 12), (n1, -b["v"] * 12))]
            b["pts"] = np.array([n0, *on2, n1])
        else:                         # the line bends into the junction
            p, L = b["p"], len(b["p"])
            for i, q in ((b["a"], p[0].copy()), (b["b"], p[-1].copy())):
                m = min(40, L // 2)
                t = np.zeros(L)
                t[:m] = (np.cos(np.arange(m) / m * math.pi) + 1) / 2
                p += (t if i == b["a"] else t[::-1])[:, None] * (nodes[i] - q)
            c = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), 0.05, False).reshape(-1, 2).astype(float)
            c[0], c[-1] = n0, n1
            b["pts"] = c
        b["p"] = Line(b["pts"]).at(np.arange(0, arc(b["pts"])[-1], 1.0))
    return nodes, blocks


def spec(k, w):
    """The cross-section of a block whose carriageway is w wide."""
    def two(lanes, lane, median, v, center="none"):
        side = max(0.25, w / 2 - lanes * lane - median / 2)
        return RoadSpec("main", lane, side, 3.0, v * KMH, center, "lane" if side > 0.9 else "none", lanes=lanes, median=median)

    def one(lanes, lane, v):
        side = max(0.25, w / 2 - lanes * lane / 2)
        return RoadSpec("main", lane, side, 3.0, v * KMH, "none", "lane" if side > 0.9 else "none", oneway=True, lanes=lanes)
    return {"daimyo": lambda: two(3 if w > 21 else 2, 3.1, 1.6, 40), "eitai": lambda: two(3, 3.2, 2.0, 50), "hibiya": lambda: two(3, 3.1, 1.6, 50),
            "uchibori": lambda: two(3, 3.25, 3.4, 50), "east": lambda: one(4 if w > 15 else 3, 3.25, 40), "west": lambda: one(4 if w > 15 else 3, 3.25, 40),
            "first": lambda: two(1, 3.3, 0.0, 30, "dashed"), "naka": lambda: one(1, 3.2, 20)}[k]()


class Wide(Town):
    @staticmethod
    def _size_junction(J, wo, specs=None):
        """The two carriageways of 行幸通り leave room for no more than this between them."""
        Town._size_junction(J, wo, specs)
        J.radius = min(J.radius, 17.0)

    def _make_pockets(self):
        """The strips in the middle of these streets are raised, or hatched all along: no right-turn lanes in them."""


def town_of(nodes, blocks):
    cfg = town_config()
    index = {n: i for i, n in enumerate(nodes)}
    roads = [(index[b["a"]], index[b["b"]], b["pts"], spec(b["street"], b["w"])) for b in blocks]
    lights = {index[n] for n in NODES if n not in DARK}
    t = Wide.from_graph(SEED, cfg, [nodes[n] for n in nodes], roads, lights, [], name=f"marunouchi_{VERSION}")
    t.max_vehicle_dims, t.extra_lots, t.trees = (6.0, 2.0), False, []
    for J in t.junctions:             # wide streets: green for as long as it takes to walk over them
        if J.signalized:
            J.green = max(J.green, min(27.0, 5.0 + 2 * max(roads[q["road"]][3].half_width for q in J.arms) / 1.35))
    for a, b in TWINS:                # the street that crosses both has its green at both at the same time
        A, B = t.junctions[index[a]], t.junctions[index[b]]
        st = next(k for k in NODES[a] if k in NODES[b])
        phase = [next(J.groups[i] for i, q in enumerate(J.arms) if q["ins"] and blocks[q["road"]]["street"] == st) for J in (A, B)]
        B.green, B.offset = A.green, (A.offset + (phase[1] - phase[0]) * A.per) % A.cycle
    return t


# ---------------------------------------------------------------------- the ground
def disc(r):
    n = int(r / RES)
    y, x = np.ogrid[-n:n + 1, -n:n + 1]
    return (x * x + y * y <= n * n).astype(np.uint8)


def draw_missing(road, isle, nodes, blocks):
    """The carriageways that the 3D city model lacks, along the lines of the map, with round corners."""
    m = G.Mask()
    for b in blocks:
        if b["street"] in WIDTH:
            strip(m, b["p"], b["w"])
    i, j = int((UNMEASURED[0] - m.x0) / RES), int((m.y1 - UNMEASURED[1]) / RES)
    m.a[:, i:], m.a[:j] = 0, 0
    road.a |= m.a
    for n in ("D", "D2", "E", "E2"):  # (only the corners that lie there)
        x, y = int((nodes[n][0] - m.x0) / RES), int((m.y1 - nodes[n][1]) / RES)
        box = (slice(max(0, y - 420), y + 420), slice(max(0, x - 420), x + 420))
        c = cv2.morphologyEx(np.pad(road.a[box], 120), cv2.MORPH_CLOSE, disc(9.0))[120:-120, 120:-120].copy()
        X = np.arange(box[1].start, box[1].start + c.shape[1])
        c[:, X > i + 100] = 0
        road.a[box] |= c
    s = G.Mask()
    for b in blocks:
        if b["street"] == "uchibori":
            strip(s, b["p"], 3.4)
    s.a[:j] = 0
    isle.a |= s.a


def surfaces(cache):
    paths = [G.fetch(f"{k}/{m}_{k}", cache) for k in ("bldg", "tran") for m in SHEETS]
    n = len(SHEETS)
    with cf.ProcessPoolExecutor(8) as ex:
        a, b = ex.map(read_buildings, paths[:n]), ex.map(read_roads, paths[n:])
        found, areas = [f for r in a for f in r], [f for r in b for f in r]
    road, walk, isle = G.Mask(), G.Mask(), G.Mask()
    for code, q in areas:
        {"1000": road, "1020": road, "3000": isle}.get(code, walk).fill(q)
    road.a = cv2.morphologyEx(road.a | isle.a, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return found, road, walk, isle


def crossings(town, isle):
    """The islands stop short of the zebras and of the middle of the junctions."""
    cut = G.Mask()
    for q in town.crosswalks:
        cut.fill(np.asarray(q))
    for J in town.junctions:
        if len(J.arms) > 2:
            cut.fill(np.asarray(J.road_poly))
    isle.a &= 1 - cv2.dilate(cut.a, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(isle.a, connectivity=4)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] * RES * RES < 3:
            isle.a[lab == i] = 0


def read_towers(path):
    """What stands high round the box: simple outlines for the skyline."""
    G.BOX = (-1000, -900, 1000, 1200)
    x0, y0, x1, y1 = BOX
    out = []
    for b in G.read_buildings(path):
        h, (x, y) = b["h"] or b["z1"] - b["z0"], b["ring"][:, :2].mean(0)
        p = G.simple(b["ring"], 1.5) if h > (30 if x0 - 200 < x < x1 + 200 and y0 - 200 < y < y1 + 200 else 60) else None
        if p is not None and not (x0 - 5 < x < x1 + 5 and y0 - 5 < y < y1 + 5):
            out.append({"p": r2(p), "h": round(h, 1), "floors": b["floors"]})
    return out


def towers(cache):
    with cf.ProcessPoolExecutor(4) as ex:
        return [t for r in ex.map(read_towers, [G.fetch(f"bldg/{m}_bldg", cache) for m in SHEETS]) for t in r]


def natural(osm):
    """Lawns and groves of the map (polygons), and its trees."""
    by = {e["id"]: e for e in osm["elements"]}
    x0, y0, x1, y1 = BOX[0] - 260, BOX[1] - 160, BOX[2], BOX[3]
    lawn, wood, pool = [], [], []
    for e in osm["elements"]:
        t = e.get("tags", {})
        if e["type"] != "way" or len(e["nodes"]) < 4 or e["nodes"][0] != e["nodes"][-1]:
            continue
        kind = pool if t.get("natural") == "water" else wood if t.get("natural") == "wood" or t.get("landuse") == "forest" else lawn if t.get("landuse") == "grass" else None
        if kind is None:
            continue
        p = np.array([G.xy(by[n]["lat"], by[n]["lon"]) for n in e["nodes"][:-1]], float)
        if p[:, 0].max() < x0 or p[:, 0].min() > x1 or p[:, 1].max() < y0 or p[:, 1].min() > y1 or cv2.contourArea(p.astype(np.float32)) > 4e4:
            continue
        kind.append({"outer": r2(p if cv2.contourArea(p.astype(np.float32), True) < 0 else p[::-1]), "holes": []})
    tree = [G.xy(e["lat"], e["lon"]) for e in osm["elements"] if e["type"] == "node" and e.get("tags", {}).get("natural") == "tree"]
    return lawn, wood, pool, [[round(float(x), 2), round(float(y), 2), *V.tree(x, y)] for x, y in tree if x0 < x < x1 and y0 < y < y1]


def polygon(p):
    m = G.Mask()
    m.fill(np.asarray(p, float))
    return m.a


def grounds(road, walk, lawn, wood, pool):
    """What lies between the streets, each patch of it once: moats, the castle's hill, lawns, groves, pools, gravel, paving."""
    left = 1 - (road.a | walk.a)
    out, pile = {}, {"moat": [polygon(q) for q in V.MOATS], "castle": [polygon(V.WALLS["castle"])], "pool": [polygon(q["outer"]) for q in pool],
                     "wood": [polygon(q["outer"]) for q in wood], "lawn": [polygon(q["outer"]) for q in lawn] + [polygon(q) for q in (V.BANK, *V.BEDS)], "gravel": [polygon(V.PARK)]}
    for k, l in pile.items():
        a = np.zeros_like(left)
        for q in l:
            a |= q
        out[k] = a & left
        left &= 1 - a
    out["paved"] = left
    return out


def groves(wood, castle, solid):
    """Trees in the groves of the map, and along the wall on the castle's hill."""
    r = np.random.default_rng(SEED)
    out = []
    m = G.Mask()
    x1, y1 = m.x0 + m.W * RES, m.y1 - m.H * RES
    wall = Line(V.WALLS["castle"])
    W = wall.at(np.arange(0, wall.L, 2.0))
    for x in np.arange(m.x0, x1, 7.0):
        for y in np.arange(y1, m.y1, 7.0):
            p = (x + r.uniform(-2.4, 2.4), y + r.uniform(-2.4, 2.4))
            i, j = int((p[0] - m.x0) / RES), int((m.y1 - p[1]) / RES)
            if not (12 <= i < m.W - 12 and 12 <= j < m.H - 12) or solid[j, i]:
                continue
            if castle[j, i]:
                d = np.hypot(*(W - p).T).min()
                if 3.5 < d < 42 and castle[j - 12:j + 13, i - 12:i + 13].all():
                    out.append([round(p[0], 1), round(p[1], 1), "pine" if r.random() < 0.45 else "ever", round(r.uniform(7, 11), 1), V.WALLS["h"]])
            elif wood[j - 5:j + 6, i - 5:i + 6].all():
                out.append([round(p[0], 1), round(p[1], 1), "pine" if r.random() < 0.25 else "ever", round(r.uniform(6.5, 10.5), 1)])
    return out


def skyline():
    """The made-up houses that close the view to the south."""
    r = np.random.default_rng(SEED + 1)
    out = []
    for a, b, step, lo, hi in V.SKYLINE:
        a, b = np.array(a, float), np.array(b, float)
        L = np.hypot(*(b - a))
        for s in np.arange(step / 2, L, step):
            c = a + (b - a) * (s + r.uniform(-0.18, 0.18) * step) / L + r.uniform(-45, 45) * np.array([0.25, 0.97])
            w, d, h, t = r.uniform(0.28, 0.46) * step, r.uniform(11, 20), round(lo + (hi - lo) * r.random() ** 1.6, 1), math.radians(r.choice([14, 28]))
            u, v = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
            out.append({"p": r2([c - u * w - v * d, c + u * w - v * d, c + u * w + v * d, c - u * w + v * d]), "h": h, "floors": round(h / 4.2)})
    return out


def yonder():
    """The edge of the park before them: three rows of tall trees."""
    r = np.random.default_rng(SEED + 2)
    line = Line(V.YONDER)
    out = []
    for k in range(3):
        for s in np.arange(4 + 3 * k, line.L - 4, 9.0):
            p = line.at(np.array([s + r.uniform(-3, 3)]))[0] + np.array([0.3, -0.95]) * (10 * k + r.uniform(-3, 3))
            out.append([round(p[0], 1), round(p[1], 1), "ginkgo" if r.random() < 0.10 else "ever", round(r.uniform(12.5, 19), 1), 0.12])
    return out


# ---------------------------------------------------------------------- the survey on the plan
def ways(blocks):
    out = {}
    for b in blocks:
        out.setdefault(b["street"], []).extend(b["pts"].tolist() if b["street"] not in out else b["pts"].tolist()[1:])
    return {k: Line(p) for k, p in out.items()}


def along(road, way, k, side, s, d):
    """The point beside street k, d metres beyond the edge of its carriageway (side 1: on its left), and the heading."""
    w = way[k]
    p, u = w.at(s), w.u(s)
    n = np.array([-u[1], u[0]]) * side
    e = np.arange(2.0, 24.0, 0.1)
    on = road.at(p[0] + n[0] * e, p[1] + n[1] * e)
    if on.all():
        return None
    q = p + n * (e[int(np.argmin(on))] + d)
    return float(q[0]), float(q[1]), math.atan2(u[1], u[0])


def rows(road, walk, isle, way, nodes, blds):
    """Trees, hedges, lamps and the like in rows along the kerbs; none on the junctions, on a carriageway or in a house."""
    solid = G.Mask()
    for b in blds:
        solid.fill(np.asarray(b["p"], float))
    out = {"trees": [], "hedges": [], "things": []}
    free = lambda x, y, r: not any(road.at(x + a * r, y + c * r) or solid.at(x + a * r, y + c * r) for a, c in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)))  # noqa: E731
    clear = lambda x, y, m: all(math.dist((x, y), c) > m for n, c in nodes.items() if isinstance(n, str))  # noqa: E731
    for kind, k, side, s0, s1, step, d, *v in V.ROWS:
        L = way[k].L
        for s in np.arange(s0, min(L, s1) - 0.5, step):
            q = along(road, way, k, side, s, d)
            if q is None or not free(q[0], q[1], 0.25 if kind == "hedge" else 0.4) or not clear(q[0], q[1], {"hedge": 27, "ginkgo": 29}.get(kind, 24)):
                continue
            if kind == "hedge":
                out["hedges"].append([round(q[0], 2), round(q[1], 2), round(q[2], 2), *v])
            elif kind in ("ginkgo", "bare", "pine", "ever"):
                out["trees"].append([round(q[0], 2), round(q[1], 2), kind, *v])
            else:
                out["things"].append({"k": kind, "x": round(q[0], 2), "y": round(q[1], 2), "th": round(q[2] + (0 if side > 0 else math.pi), 3), "v": v})
    for kind, k, s0, s1, step, *v in V.MIDDLE:      # what stands on the islands
        for s in np.arange(s0, min(way[k].L, s1), step):
            p, u = way[k].at(s), way[k].u(s)
            e = next((e for e in (0, .3, -.3, .6, -.6, .9, -.9, 1.3, -1.3) if all(isle.at(p[0] - u[1] * (e + a), p[1] + u[0] * (e + a)) for a in (-.35, 0, .35))), None)
            if e is not None:
                q = {"k": kind, "x": round(p[0] - u[1] * e, 2), "y": round(p[1] + u[0] * e, 2), "th": round(math.atan2(u[1], u[0]), 3), "v": v}
                if kind == "hedge":
                    out["hedges"].append([q["x"], q["y"], q["th"], *v])
                else:
                    out["things"].append(q)
    for kind, k, s, d, *v in V.THINGS:
        p, u = way[k].at(s), way[k].u(s)
        out["things"].append({"k": kind, "x": round(p[0] - u[1] * d, 2), "y": round(p[1] + u[0] * d, 2), "th": round(math.atan2(u[1], u[0]), 3), "s": 1 if d >= 0 else -1, "v": v})
    for bed in V.BEDS:
        a, b, c, e = (np.array(p, float) for p in bed)
        L, w = math.dist(a, b), math.dist(b, c)
        u, n = (b - a) / L, (c - b) / w
        out["trees"] += [[*r2(a + u * s + n * w * t), "bare", 8.5] for t in (0.3, 0.75) for s in np.arange(5, L - 3, 9.0)]
        out["things"] += [{"k": "bench", **dict(zip("xy", r2(p))), "th": round(math.atan2(u[1], u[0]), 3), "v": []} for t in (-0.6, w + 0.6) for s in np.arange(5, L - 3, 6.0) for p in [a + u * s + n * t]]
    return out


def hatch(town, blocks, k, half):
    """White lines along the strip in the middle of a street and stripes across it."""
    for rd, b in zip(town.roads, blocks):
        if b["street"] != k or rd.length < 30:
            continue
        q, m = Line(rd.center), []
        S = np.arange(1.0, rd.length - 6.5, 0.5)
        for o in (-half, half):
            P, U = q.at(S), q.u(S)
            N = np.stack([-U[:, 1], U[:, 0]], 1)
            m.append(np.concatenate([P + N * (o - 0.075), (P + N * (o + 0.075))[::-1]]))
        for s in np.arange(2.0, rd.length - 9, 2.6):
            at = lambda s, o: q.at(s) + np.array([-1, 1]) * q.u(s)[::-1] * o  # noqa: B023, E731
            m.append(np.array([at(s, -half), at(s + 0.45, -half), at(s + 0.45 + 2 * half, half), at(s + 2 * half, half)]))
        town.markings.extend(m)


ARROW = {"s": [[(-.08, 0), (.08, 0), (.08, 3.2), (-.08, 3.2)], [(-.42, 3.0), (.42, 3.0), (0, 5.0)]],
         "l": [[(-.08, 0), (.08, 0), (.08, 3.7), (-.08, 3.7)], [(-.52, 3.2), (-.08, 3.2), (-.08, 3.7), (-.52, 3.7)], [(-.52, 2.45), (-.52, 4.45), (-1.05, 3.45)]]}
ARROW["sl"] = [*ARROW["s"], [(-.52, 1.2), (-.08, 1.2), (-.08, 1.65), (-.52, 1.65)], [(-.52, 0.5), (-.52, 2.35), (-1.05, 1.42)]]
ARROW["r"] = [[(-x, y) for x, y in q][::-1] for q in ARROW["l"]]
ARROW["sr"] = [[(-x, y) for x, y in q][::-1] for q in ARROW["sl"]]


def arrows(town):
    """Arrows on the lanes before the lights, as each may go on."""
    for L in town.lanes:
        if L.kind != "road" or L.signal is None or L.nlanes < 2 or L.length < 45:
            continue
        t = {town.lanes[c].turn for c in L.succ}
        a = ("s" if "straight" in t else "") + ("l" if "left" in t else "") + ("r" if "right" in t else "")
        for back in (17.0, 42.0):
            if a not in ARROW or L.length < back + 24:
                continue
            p = np.asarray(L.poly.interp(L.length - back))
            h = float(L.poly.heading(L.length - back))
            u, n = np.array([math.cos(h), math.sin(h)]), np.array([math.sin(h), -math.cos(h)])
            town.markings.extend(np.array([p + n * x + u * y for x, y in q]) for q in ARROW[a])


def station(found):
    """The station: its outline, and its roofs as they slope (x, y, height above the ground)."""
    b = min(found, key=lambda b: math.dist(b["ring"][:, :2].mean(0), V.STATION))
    return b, [[[round(float(v), 1) for v in (x, y, z - b["z0"])] for x, y, z in q] for q in b["roofs"]]


def looks(blds):
    out = {}
    for x, y, look in V.HOUSES:
        i = next((i for i, b in enumerate(blds) if cv2.pointPolygonTest(b["p"].reshape(-1, 1, 2), (float(x), float(y)), False) >= 0), None)
        if i is None:
            print("no house at", x, y)
        else:
            out[i] = look
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "plateau"))
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "towns"))
    a = ap.parse_args()
    found, road, walk, isle = surfaces(a.cache)
    with open(os.path.join(ROOT, "data", "osm", "osm_marunouchi.json")) as f:
        osm = json.load(f)
    nodes, blocks = network(osm, road)
    draw_missing(road, isle, nodes, blocks)
    for b in blocks:                  # hairline gaps between the sheets, and crossings laid like a sidewalk, are road
        strip(road, b["p"], b["w"] - 0.8)
    st, roofs = station(found)
    found = [b for b in found if b is not st]
    keep = road.a.copy()
    found = G.clear(found, road, blocks)
    road.a = keep                     # (canopies over the forecourt do not take its lanes away)
    town = town_of(nodes, blocks)
    hatch(town, blocks, "daimyo", 0.8)
    arrows(town)
    crossings(town, isle)
    isle.a &= road.a
    mid = G.Mask()                    # the promenade between the carriageways of 行幸通り, the square before the station
    way = ways(blocks)
    mid.fill(np.concatenate([way["east"].p, way["west"].p]))
    mid.fill(np.array(V.SQUARE, float))
    foot = G.Mask()                   # sidewalks along the streets that the model lacks
    for b in blocks:
        if b["street"] in WIDTH:
            strip(foot, b["p"], b["w"] + 12)
    foot.a[:, int((UNMEASURED[0] - foot.x0) / RES):], foot.a[:int((foot.y1 - UNMEASURED[1]) / RES)] = 0, 0
    road.a &= 1 - isle.a
    walk.a = cv2.morphologyEx(road.a | walk.a | mid.a | foot.a | isle.a, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & (1 - road.a)
    for q in V.BEDS:
        walk.a &= 1 - polygon(q)
    data = export_town(town)
    R, pad = Raster(BOX, RES), int(20 / RES)
    cut = lambda m: m[pad:pad + R.H, pad:pad + R.W]  # noqa: E731
    data["surfaces"] = {"road": trace_shapes(cut(road.a), R, 4.0), "sidewalk": trace_shapes(cut(walk.a), R, 2.0)}
    data["bbox"], data["origin"], data["far_town"] = list(BOX), [0.0, 0.0], False
    data["source"] = {"osm": "data/osm/osm_marunouchi.json", "plateau": "13101 千代田区 2025", "survey": "scripts/marunouchi_survey.py"}
    data["attribution"] = "© OpenStreetMap contributors (ODbL) / 国土交通省 PLATEAU を加工して作成"
    data["streets"] = {k: [i for i, b in enumerate(blocks) if b["street"] == k] for k in STREETS}
    data["nodes"] = {n: i for i, n in enumerate(nodes) if isinstance(n, str)}
    blds = G.buildings(found, road, walk)
    lawn, wood, pool, tree = natural(osm)
    land = grounds(road, walk, lawn, wood, pool)
    solid = G.Mask()
    for b in blds:
        solid.fill(b["p"])
    ring = G.simple(st["ring"], 0.3)
    data["marunouchi"] = {
        "looks": looks(blds), "towers": towers(a.cache) + skyline(),
        "station": {"p": r2(ring), "roofs": roofs}, "isles": trace_shapes(cut(isle.a), R, 2.0),
        "ground": {k: trace_shapes(cut(a), R, 3.0) for k, a in land.items() if a.any()}, "moats": V.MOATS, "walls": V.WALLS, "trees": tree + groves(land["wood"], land["castle"], solid.a) + yonder(),
        "rows": rows(road, walk, isle, way, nodes, [*blds, {"p": ring}]), "ways": {k: r2(w.at(np.arange(0, w.L, 2.0))) for k, w in way.items()}}
    raw = G.pack(blds)
    path = os.path.join(a.out, f"town_marunouchi_{VERSION}.json")
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(a.out, f"marunouchi_{VERSION}.bin"), "wb") as f:
        f.write(raw)
    s = {k: 0.0 for k in STREETS}
    for b in blocks:
        L = arc(b["pts"])[-1]
        print(f"{b['street']:9} {str(b['a']):20} -> {str(b['b']):20} {L:6.1f} m, {b['w']:.1f} m wide, from s = {s[b['street']]:.0f}")
        s[b["street"]] += L
    for n in NODES:
        print(n, r2(nodes[n]), f"r = {town.junctions[data['nodes'][n]].radius:.1f}", end="; ")
    print("\n", len(nodes), "junctions,", len(blocks), "blocks,", len(blds), "buildings,", len(data["marunouchi"]["looks"]), "of them surveyed,", len(raw), "+", os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
