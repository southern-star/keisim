#!/usr/bin/env python3
"""浅草 (Taito, Tokyo): the old town round 雷門 for KeiSim Next (web/next, ?place=asakusa).

    uv run scripts/export_asakusa.py          # -> web/towns/town_asakusa_v1.json and web/towns/asakusa_v1.bin

オレンジ通り with its red paving, 伝法院通り along the wall of the temple, 浅草中央通り, 雷門通り and 馬道通り down to the bridge over the
隅田川. The land is flat.

Which street goes where, and in which direction, is OpenStreetMap's (data/osm/osm_asakusa.json). What is measured is PLATEAU's,
the 3D city model of the Ministry of Land, Infrastructure, Transport and Tourism (台東区 2025, 墨田区 2025, CityGML), read as
scripts/export_ginza.py reads it: carriageways, sidewalks, the middle of the streets, the buildings, the roofs over the arcades
and sidewalks, and the slopes of the temple's roofs. The files (three, 27 MB) are fetched once into --cache and not kept in git.
No textures and no names of buildings are taken. What the houses look like is told by a survey of a driving video
(scripts/asakusa_survey.py), which says too what is made up. Made up here: that 伝法院通り is driven to the east only, the narrow
sidewalks along it, the order in which the lights before the bridge change, and the broken lines that lead right turns there.

Map data (c) OpenStreetMap contributors, ODbL 1.0. Buildings and road surfaces: 国土交通省 PLATEAU（3D都市モデル 東京都台東区・墨田区
2025年度）を加工して作成.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from keisim.realworld import town_config  # noqa: E402
from keisim.roadnet import Raster, RoadSpec, Town  # noqa: E402
from scripts import asakusa_survey as V  # noqa: E402
from scripts import export_ginza as G  # noqa: E402
from scripts import export_roppongi as P  # noqa: E402
from scripts.export_akasaka import Line, arc, strip  # noqa: E402
from scripts.export_marunouchi import arrows  # noqa: E402
from scripts.export_town import export_town, r2, trace_shapes  # noqa: E402

VERSION, SEED = "v1", 8520
G.ORIGIN = (35.7120, 139.7955)        # latitude, longitude of the plan's (0, 0)
G.BOX = BOX = (-360.0, -280.0, 420.0, 330.0)  # west, south, east, north [m]: what is drawn in full
G.PLATEAU = ("https://assets.cms.plateau.reearth.io/assets/80/45b2b1-5a88-40ab-9877-70b540b8707e/"
             "13106_taito-ku_city_2025_citygml_1_op/udx/")
EAST = ("https://assets.cms.plateau.reearth.io/assets/af/d16ede-837d-458a-af51-16771bbb96d8/"
        "13107_sumida-ku_pref_2025_citygml_1_op/udx/")
SHEET, ACROSS = "53394653", "53394654"      # 台東区; 墨田区 across the river, for the skyline
RES, KMH = G.RES, 1 / 3.6

# The streets: the ways of the map one after another, turned round where the number is negative; two lists: the two carriageways,
# whose middle is taken. Then how far they go on beyond their outermost junctions (m).
STREETS = {
    "kaminari": (([722841716, 1126144531, 724813381], [-438137485, -236999711, -958385272, -863269431, -30931326]), 205, 0),
    "orange": (([-54681242],), 0, 0),
    "naka": (([438132738, 1488826252, 1488826251],), 0, 130),
    "denpo": (([-170057187, -30705379],), 56, 0),
    "central": (([41966750],), 0, 0),
    "umamichi": (([173185152, 683457663, 682270676], [-26457335]), 200, 0),
    "namiki": (([863269430, 1013426567, 156938695], [-438132736, -23363176]), 0, 120),
    "edo_n": (([683457664, 1205471483], [-1205471482, -381697489]), 0, 190),
    "edo_s": (([1061617399], [-237393906]), 0, 120),
    "azuma": (([-1323092999, -54680194, -54680197],), 0, 160)}
NODES = {"O": ("kaminari", "orange", "naka"), "A": ("kaminari", "central"), "G": ("kaminari", "namiki"),
         "Z": ("kaminari", "umamichi", "edo_n", "edo_s", "azuma"), "D": ("denpo", "orange"), "C": ("denpo", "central"),
         "M": ("umamichi", "denpo")}
LIGHTS = {"O", "G", "Z", "M"}
REACH = {"kaminari": 20.0, "orange": 13.0, "denpo": 10.0, "central": 10.0, "umamichi": 18.0, "edo_n": 20.0}      # m: how far off the houses of a street stand at most
TURN = {"kaminari": 0, "azuma": 0, "umamichi": 1, "edo_n": 2, "edo_s": 2}      # which streets have green together before the bridge
HOUSE = {1210, 1221, 1230, 1310, 1320, 1420}      # the uses of what counts as a house in the grounds of the temple too
NARROW = {"denpo": 4.0}               # m: the part of a street without sidewalks that is left to the cars
# the river: its west bank runs through this point, in this direction; so wide
BANK, FLOW, WIDE = (264.5, -173.6), (0.54, 0.8417), 138.0


def read_roads(path):
    return G.read_roads(path)         # (named here, so that the worker processes have this file's BOX and ORIGIN)


def read_buildings(path):
    return G.read_buildings(path)


def spec(k, w):
    """The cross-section of a block whose carriageway is w wide."""
    def two(lanes, lane, walk, v, center="none", median=0.0):
        side = max(0.25, w / 2 - lanes * lane - median / 2)
        return RoadSpec("main", lane, side, walk, v * KMH, center, "lane" if side > 0.9 else "none", lanes=lanes, median=median)

    def one(lane, v):
        return RoadSpec("residential", lane, max(0.2, w / 2 - lane / 2), 0.0, v * KMH, "none", "none", oneway=True)
    return {"kaminari": lambda: two(2, 3.1, 3.5, 40, "yellow", 1.2), "umamichi": lambda: two(2, 3.1, 3.0, 40, "yellow"), "edo_n": lambda: two(2, 3.1, 3.0, 50),
            "edo_s": lambda: two(2, 3.1, 3.0, 50), "azuma": lambda: two(2, 3.1, 3.0, 50), "namiki": lambda: two(1, 3.2, 2.5, 30),
            "orange": lambda: two(1, 3.0, 2.0, 30, "dashed"), "naka": lambda: two(1, 3.0, 2.0, 30, "dashed"),
            "denpo": lambda: one(3.2, 20), "central": lambda: one(3.2, 20)}[k]()


class Old(Town):
    @staticmethod
    def _size_junction(J, wo, specs=None):
        """Five streets meet before the bridge, two of them at a sharp angle: no larger than what is there."""
        Town._size_junction(J, wo, specs)
        J.radius = min(J.radius, V.RADIUS.get(getattr(J, "id", None), 24.0))

    def _make_pockets(self):
        """The strip along the middle of 雷門通り keeps the two directions apart; it is no lane for turning right."""

    def _median_markings(self, road, strip, mw):
        """One line along the middle of it: two with stripes between them looked like a lane more to KeiPilot, which kept away."""
        self.markings_yellow.append(strip(road.center, 0.0, mw))

    def _make_yields(self):
        """Before the bridge three phases: the two streets from the north come in side by side and cannot go together."""
        J = self.junctions[self.five]
        J.phases, J.groups = 3, [TURN[self.names[a["road"]]] for a in J.arms]
        for arm, g in zip(J.arms, J.groups):
            for lid in arm["ins"]:
                self.lanes[lid].signal = (J.id, g)
        super()._make_yields()


class Crossings:
    ZEBRAS = [*V.ZEBRAS, *V.PLAIN]


def town_of(nodes, blocks):
    cfg = town_config()
    index = {n: i for i, n in enumerate(nodes)}
    V.RADIUS = {index[n]: r for n, r in V.RADII.items()}
    roads = [(index[b["a"]], index[b["b"]], b["pts"], spec(b["street"], b["w"])) for b in blocks]
    Old.five, Old.names = index["Z"], [b["street"] for b in blocks]
    t = Old.from_graph(SEED, cfg, [nodes[n] for n in nodes], roads, {index[n] for n in LIGHTS}, [], name=f"asakusa_{VERSION}", zebras=P.zebras(blocks, Crossings))
    t.max_vehicle_dims, t.extra_lots, t.trees = (6.0, 2.0), False, []
    for J in t.junctions:             # wide streets: green for as long as it takes to walk over them
        if J.signalized:
            J.green = max(J.green, min(27.0, 5.0 + 2 * max(roads[q["road"]][3].half_width for q in J.arms) / 1.35))
    return t


def unpaint(town, blocks):
    """People cross there, but nothing is painted: no stripes, no stop lines, no signs of a zebra ahead."""
    for i, s in P.zebras(blocks, type("Q", (), {"ZEBRAS": V.PLAIN})):
        c = Line(blocks[i]["pts"]).at(s)
        town.markings = [q for q in town.markings if np.hypot(*(np.asarray(q).mean(0) - c)) > 62 or np.ptp(np.asarray(q), axis=0).max() > 12]


def deep(a, b, m):
    """A turn from the end of lane a to the beginning of lane b that goes straight on for m metres first."""
    a, b = np.array(a, float), np.array(b, float)
    u, v = a[-1] - a[-2], b[1] - b[0]
    u, v = u / np.hypot(*u), v / np.hypot(*v)
    p, q, t = a[-1] + u * m, b[0], np.linspace(0, 1, 17)[:, None]
    k = 1.25 * np.hypot(*(q - p))
    curve = (2 * t**3 - 3 * t**2 + 1) * p + (t**3 - 2 * t**2 + t) * k * u + (3 * t**2 - 2 * t**3) * q + (t**3 - t**2) * k * v
    return np.vstack([a[-1] + np.arange(0, m, 2.0)[:, None] * u, curve]).round(3).tolist()


def dashes(pts, sides, on=2.0, off=2.0, w=0.15):
    """Broken lines beside a turn, as they lead the cars through a wide junction."""
    L, out = Line(np.array(pts, float)), []
    for s in np.arange(1.0, L.L - on, on + off):
        t = np.linspace(s, s + on, 5)
        p, u = L.at(t), L.at(np.minimum(t + 0.2, L.L)) - L.at(t - 0.2)
        n = np.stack([-u[:, 1], u[:, 0]], -1) / np.hypot(*u.T)[:, None]
        for d in sides:
            out.append(np.vstack([p + n * (d - w / 2), (p + n * (d + w / 2))[::-1]]).round(2).tolist())
    return out


# ---------------------------------------------------------------------- the ground
def read_all(cache):
    """(houses, areas of the streets, shapes of the temple, far houses): every file is read by a process of its own."""
    west, tran = G.fetch(f"bldg/{SHEET}_bldg", cache), G.fetch(f"tran/{SHEET}_tran", cache)
    G.PLATEAU, old = EAST, G.PLATEAU
    east = G.fetch(f"bldg/{ACROSS}_bldg", cache)
    G.PLATEAU = old
    with cf.ProcessPoolExecutor(5) as ex:
        a, b, c, d, e = [ex.submit(f, p) for f, p in ((read_buildings, west), (read_roads, tran), (read_shapes, west), (read_towers, west), (read_towers, east))]
        return a.result(), b.result(), c.result(), d.result() + e.result()


def surfaces(areas):
    road, walk, isle = G.Mask(), G.Mask(), G.Mask()
    for code, q in areas:
        {"1000": road, "1020": road, "3000": isle}.get(code, walk).fill(q)
    road.a = cv2.morphologyEx(road.a | isle.a, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return road, walk


def narrow(road, walk, nodes, blocks):
    """The sides of the streets that people walk in are laid as sidewalks, but for the last metres before the junctions;
    on the left of 伝法院通り, where no street comes in, they go on past the gate."""
    for name, width in NARROW.items():
        parts = [b for b in blocks if b["street"] == name]
        whole = np.concatenate([b["p"] for b in parts])
        whole = whole[np.r_[True, np.hypot(*np.diff(whole, axis=0).T) > 0.05]]
        m, c = G.Mask(), G.Mask()
        for b in parts:
            far = np.min([np.hypot(*(b["p"] - nodes[n]).T) for n in (b["a"], b["b"]) if isinstance(n, str)], 0)
            strip(m, b["p"][(far > 8.5) & (np.hypot(*(b["p"] - nodes["M"]).T) > 15)], b["w"] + 1.5)
        t = np.gradient(whole, axis=0)
        t /= np.hypot(*t.T)[:, None]
        side = max(b["w"] for b in parts) + 1.0
        strip(m, (whole + np.stack([-t[:, 1], t[:, 0]], 1) * side / 2)[np.hypot(*(whole - nodes["M"]).T) > 15], side)
        strip(c, whole, width)
        side = m.a & road.a & (1 - c.a)
        road.a &= 1 - side
        walk.a |= side


def straighten(surfaces, blocks):
    """The kerbs that narrow() made, exactly beside the middle of the street: along a line that runs a little askew the
    pixels leave a step every few metres. Both outlines get the same points."""
    for b in blocks:
        if b["street"] not in NARROW:
            continue
        p, half = b["p"], NARROW[b["street"]] / 2
        t = np.gradient(p, axis=0)
        t /= np.hypot(*t.T)[:, None]
        n = np.stack([-t[:, 1], t[:, 0]], 1)

        def place(q):
            """(which point of the middle line, which side) of a point on one of these kerbs."""
            d = q - p
            k = int(np.argmin(np.hypot(*d.T)))
            off = float(d[k] @ n[k])
            return (k, 1 if off > 0 else -1) if abs(abs(off) - half) < 0.22 and abs(d[k] @ t[k]) < 1.2 else None

        for shapes in surfaces.values():
            for ring in [r for s in shapes for r in [s["outer"], *s["holes"]]]:
                at, out, i = [place(np.array(q)) for q in ring], [], 0
                while i < len(ring):
                    j = i
                    while at[i] and j + 1 < len(ring) and at[j + 1] and at[j + 1][1] == at[i][1]:
                        j += 1
                    if j == i or at[i][0] == at[j][0]:
                        out.append(ring[i])
                        i += 1
                        continue
                    k0, k1, side = at[i][0], at[j][0], at[i][1]
                    line = range(k0, k1 + 1) if k1 > k0 else range(k0, k1 - 1, -1)
                    out += [[round(float(v), 3) for v in p[k] + n[k] * half * side] for k in line]
                    i = j + 1
                ring[:] = out


def roofs(found, road, walk):
    """The roofs over arcades and sidewalks are no houses: (houses, roofs)."""
    out, houses = [], []
    for b in found:
        if b["use"] == 0 and b["floors"] == 0:
            m = G.Mask()
            m.fill(b["ring"])
            if (m.a & (road.a | walk.a)).sum() > 0.45 * m.a.sum():
                if abs(cv2.contourArea(b["ring"][:, :2].astype(np.float32))) > 40:      # else a gate across a street: the survey has it
                    out.append(b)
                continue
        houses.append(b)
    return houses, out


def read_shapes(path):
    """The walls and roofs of what stands in the grounds of the temple, as they are: [(ring on the plan, zero, walls, roofs)]."""
    out, area = [], np.array(V.PRECINCT, np.float32).reshape(-1, 1, 2)
    with gzip.open(path) as f:
        for _, el in ET.iterparse(f, events=("end",)):
            t = G.local(el.tag)
            if t == "appearanceMember":
                el.clear()
            if t != "Building":
                continue
            wall, roof, ring, z0, use = [], [], None, 0.0, 0
            for c in el.iter():
                k = G.local(c.tag)
                if k in ("lod0RoofEdge", "lod0FootPrint") and ring is None:
                    q = G.rings(c)
                    ring = max(q, key=lambda r: cv2.contourArea(r[:, :2].astype(np.float32))) if q else None
                elif k == "lod1Solid":
                    z0 = min(float(r[:, 2].min()) for r in G.rings(c))
                elif k == "WallSurface":
                    wall += G.rings(c)
                elif k == "RoofSurface":
                    roof += G.rings(c)
                elif k == "detailedUsage":
                    use = int(c.text)
            el.clear()
            if use not in HOUSE and ring is not None and cv2.pointPolygonTest(area, tuple(float(v) for v in ring[:, :2].mean(0)), False) >= 0:
                out.append((ring, z0, wall, roof))
    return out


def shape(q, z0):
    return [[round(float(v), 2) for v in (x, y, z - z0)] for x, y, z in q]


def read_towers(path):
    """What stands high round the box: simple outlines for the skyline."""
    x0, y0, x1, y1 = BOX
    out, G.BOX = [], (-1000, -1000, 1300, 1100)
    found, G.BOX = G.read_buildings(path), BOX      # (the process may read another file after this one)
    for b in found:
        h, (x, y) = b["h"] or b["z1"] - b["z0"], b["ring"][:, :2].mean(0)
        p = G.simple(b["ring"], 1.5) if h > (9 if x0 - 110 < x < x1 + 260 and y0 - 110 < y < y1 + 110 else 20 if x0 - 220 < x < x1 + 420 and y0 - 220 < y < y1 + 220 else 34) else None
        if p is not None and not (x0 - 5 < x < x1 + 5 and y0 - 5 < y < y1 + 5):
            out.append({"p": r2(p), "h": round(h, 1), "floors": b["floors"]})
    return out


def polygon(p):
    m = G.Mask()
    m.fill(np.asarray(p, float))
    return m.a


def river():
    """The river as one polygon, cut off a little way beyond the plan."""
    c, u, n = np.array(BANK), np.array(FLOW), np.array([FLOW[1], -FLOW[0]])
    return r2([c + u * a + n * b for a, b in ((-420, 0), (-420, WIDE), (760, WIDE), (760, 0))][::-1])


def arcades(covers):
    """The middle lines of the covered shopping streets, piece by piece between the streets that are open to the sky, are drawn
    from the roofs of the model: [{p: outline, roofs: [[x, y, z above the ground]], h}]."""
    out = []
    for b in covers:
        p = G.simple(b["ring"], 0.3)
        z = [q for q in b["roofs"]] or [np.c_[b["ring"][:, :2], np.full(len(b["ring"]), b["z0"] + b["h"])]]
        top = max(float(q[:, 2].max()) for q in z) - b["z0"]
        out.append({"p": r2(p), "h": round(min(top, b["h"] or top), 1), "roofs": [shape(q, b["z0"]) for q in z], "long": len(z) > 20})
    return out


def groves(trees, solid):
    """Trees in the groves of the survey, where nothing stands."""
    rng, out = np.random.default_rng(SEED), []
    for q in V.GROVES:
        m, p = polygon(q) & (1 - solid.a), np.array(q, float)
        for x in np.arange(p[:, 0].min(), p[:, 0].max(), 7.0):
            for y in np.arange(p[:, 1].min(), p[:, 1].max(), 7.0):
                c = (x + rng.uniform(-2.2, 2.2), y + rng.uniform(-2.2, 2.2))
                i, j = int((c[0] - solid.x0) / RES), int((solid.y1 - c[1]) / RES)
                if m[j - 9:j + 10, i - 9:i + 10].all() and all(math.dist(c, t[:2]) > 5 for t in trees):
                    k = rng.random()
                    trees.append([*r2(c), "ever" if k < 0.62 else "ginkgo" if k < 0.80 else "bare", round(rng.uniform(7, 11.5), 1)])
    return out


def rows_of_shops(blds):
    """仲見世: {number of the house: {"row": 1 if its shops look to the east, -1 to the west}}."""
    a, b = np.array(V.NAKAMISE)
    L = np.hypot(*(b - a))
    u, out = (b - a) / L, {}
    for i, h in enumerate(blds):
        q = np.asarray(h["p"])[:, :2] - a
        s, d = q @ u, q @ np.array([-u[1], u[0]])
        if h["h"] < 6.2 and np.ptp(s) > 16 and np.ptp(d) < 11 and s.min() > -20 and s.max() < L + 20 and abs(d.mean()) < 13:
            out[i] = {"row": 1 if d.mean() > 0 else -1}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "plateau"))
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "towns"))
    a = ap.parse_args()
    found, areas, temple, far = read_all(a.cache)
    road, walk = surfaces(areas)
    with open(os.path.join(ROOT, "data", "osm", "osm_asakusa.json")) as f:
        osm = json.load(f)
    nodes, blocks = P.network(osm, road, STREETS, NODES, {})
    for b in blocks:                  # hairline gaps between the sheets, and crossings laid like a sidewalk, are road
        strip(road, b["p"], b["w"] - 0.8)
    found, covers = roofs(found, road, walk)
    area = np.array(V.PRECINCT, np.float32).reshape(-1, 1, 2)
    middle_of = lambda b: tuple(float(v) for v in b["ring"][:, :2].mean(0))  # noqa: E731
    gate = min(found, key=lambda b: math.dist(middle_of(b), V.GATE[:2]))
    found = [b for b in found if b is not gate and (b["use"] in HOUSE or cv2.pointPolygonTest(area, middle_of(b), False) < 0)]
    for b in found:                   # a mast or a tree on a shed is not its height
        top = max((float(q[:, 2].max()) - b["z0"] for q in b["roofs"]), default=1e9)
        if b["floors"] == 0 and b["h"] > top + 3:
            b["h"] = top
    keep = road.a.copy()
    found = G.clear(found, road, blocks)
    road.a = keep
    narrow(road, walk, nodes, blocks)
    town = town_of(nodes, blocks)
    arrows(town)
    unpaint(town, blocks)
    walk.a = cv2.morphologyEx(road.a | walk.a, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & (1 - road.a)
    way = P.ways(blocks)
    red = G.Mask()
    for k, s0, s1 in V.PAVED_RED:
        strip(red, way[k].at(np.arange(s0, min(s1, way[k].L), 1.0)), 9)
    data = export_town(town)
    for i, h in enumerate(data["signals"]):                  # two lights for two streets came to hang in one place: V.LIGHT for the second
        if any(math.dist(h["head"][:2], o["head"][:2]) < 1 for o in data["signals"][:i]):
            h["pole"][:2], h["head"][:2] = map(list, V.LIGHT)
    data["markings"] += data.pop("markings_yellow", [])      # two lanes each way: a solid white line along the middle
    P.trim_lines(data, keep=True)
    R, pad = Raster(BOX, RES), int(20 / RES)
    cut = lambda m: m[pad:pad + R.H, pad:pad + R.W]  # noqa: E731
    data["surfaces"] = {"road": trace_shapes(cut(road.a), R, 4.0), "sidewalk": trace_shapes(cut(walk.a), R, 2.0)}
    straighten(data["surfaces"], blocks)
    data["bbox"], data["origin"], data["far_town"] = list(BOX), [0.0, 0.0], False
    data["source"] = {"osm": "data/osm/osm_asakusa.json", "plateau": "13106 台東区 2025, 13107 墨田区 2025", "survey": "scripts/asakusa_survey.py"}
    data["attribution"] = "© OpenStreetMap contributors (ODbL) / 国土交通省 PLATEAU を加工して作成"
    data["streets"] = {k: [i for i, b in enumerate(blocks) if b["street"] == k] for k in STREETS}
    data["nodes"] = {n: i for i, n in enumerate(nodes) if isinstance(n, str)}
    blds = G.buildings(found, road, walk)
    look = P.looks(blds, way, V, REACH)
    look.update(rows_of_shops(blds))
    shapes = []
    for ring, z0, wall, roof in temple:
        c = ring[:, :2].mean(0)
        (_, size, _), high = cv2.minAreaRect(ring[:, :2].astype(np.float32)), max((float(q[:, 2].max()) - z0 for q in roof), default=0)
        if roof and size[0] * size[1] > 6 and not (min(size) < 2.4 and high < 3.8):      # (the long thin ones are the wall and what leans on it)
            kind = min((("pagoda", V.PAGODA), ("hall", V.HALL), ("inner", V.INNER)), key=lambda q: math.dist(q[1], c))
            shapes.append({"k": kind[0] if math.dist(kind[1], c) < 9 else "", "x": round(float(c[0]), 1), "y": round(float(c[1]), 1), "p": r2(G.simple(ring, 0.2)), "walls": [shape(q, z0) for q in wall], "roofs": [shape(q, z0) for q in roof]})
    solid = G.Mask()
    for p in [b["p"] for b in blds] + [np.array(q["p"]) for q in shapes]:
        solid.fill(p)
    for q in (road.a, walk.a):
        solid.a |= q
    x0, y0, x1, y1 = BOX
    trees = [[x, y, k, h] for x, y, k, h in V.TREES]
    trees += [[*r2(t), *V.tree(*t)] for t in (G.xy(e["lat"], e["lon"]) for e in osm["elements"] if e["type"] == "node" and e.get("tags", {}).get("natural") == "tree") if x0 < t[0] < x1 and y0 < t[1] < y1 and not solid.at(*t)]
    groves(trees, solid)
    data["asakusa"] = {
        "looks": look, "things": P.things(road, way, V), "rows": P.rows(road, way, nodes, blds, V, lambda n, kind: {"D": 9, "C": 7, "A": 12}.get(n, 15 if n != "Z" else 30)), "trees": trees, "towers": far, "wall": [r2(q) for q in V.WALL], "cones": [r2(q) for q in V.CONES],
        "red": trace_shapes(cut(red.a & road.a), R, 1.0), "covers": arcades(covers), "shapes": shapes, "precinct": r2(V.PRECINCT), "gate": list(V.GATE), "river": river(),
        "tower": [round(float(v), 1) for v in G.xy(35.71006, 139.8107)], "ways": {k: r2(w.at(np.arange(0, w.L, 2.0))) for k, w in way.items()}}
    minor = {l["id"]: V.WAIT[k] for k in V.WAIT for l in data["lane_graph"]["lanes"] if l["road"] in data["streets"][k]}
    for c in data["lane_graph"]["conns"]:     # who gives way there waits before the bend, not in it
        if c["from"] in minor and c.get("wait"):
            c["wait"] = min(c["wait"], minor[c["from"]])
    lanes, name = data["lane_graph"]["lanes"], {i: k for k, v in data["streets"].items() for i in v}
    for J in data["junctions"]:               # read by web/src/traffic.js
        out = {lanes[c["from"]]["road"] for c in data["lane_graph"]["conns"] if c["junction"] == J["id"] and name[lanes[c["from"]]["road"]] in V.SIDE}
        if out and not J["signalized"]:
            J["minor"] = sorted(out)
    for c in data["lane_graph"]["conns"]:
        m = V.DEEP.get((name[lanes[c["from"]]["road"]], name[lanes[c["to"]]["road"]])) if c["turn"] == "right" else None
        if m:
            c["pts"] = deep(lanes[c["from"]]["pts"], lanes[c["to"]]["pts"], m)
            data["markings"] += dashes(c["pts"], (-1.65, 1.65))
    raw = G.pack(blds)
    path = os.path.join(a.out, f"town_asakusa_{VERSION}.json")
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(a.out, f"asakusa_{VERSION}.bin"), "wb") as f:
        f.write(raw)
    s = {k: 0.0 for k in STREETS}
    for b in blocks:
        L = arc(b["pts"])[-1]
        print(f"{b['street']:9} {str(b['a']):20} -> {str(b['b']):20} {L:6.1f} m, {b['w']:.1f} m wide, from {s[b['street']]:.0f}")
        s[b["street"]] += L
    for n in NODES:
        print(n, r2(nodes[n]), f"r = {town.junctions[data['nodes'][n]].radius:.1f}", end="; ")
    q = data["asakusa"]
    print("\n", len(nodes), "junctions,", len(blocks), "blocks,", len(blds), "buildings,", len(look), "of them surveyed,", len(covers), "roofs over streets,", len(shapes), "in the temple's grounds,", len(trees), "trees,", len(q["towers"]), "far off,", len(raw), "+", os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
