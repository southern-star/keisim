#!/usr/bin/env python3
"""渋谷 (Shibuya, Tokyo): the scramble crossing and センター街 for KeiSim Next (web/next, ?place=shibuya).

    uv run scripts/export_shibuya.py         # -> web/towns/town_shibuya_v1.json and web/towns/shibuya_v1.bin

The scramble crossing before the station, 神宮通り, 井の頭通り, the street from the department store down to センター街, センター街 with its
bricks, 宇田川通り, 文化村通り and 道玄坂. The crossing lies in a valley: the land rises from it on every side.

Which street goes where, and in which direction, is OpenStreetMap's (data/osm/osm_shibuya.json). What is measured is PLATEAU's, the
3D city model of the Ministry of Land, Infrastructure, Transport and Tourism (渋谷区 2025, CityGML), read as scripts/export_ginza.py
reads it: carriageways, sidewalks, the buildings, the viaduct of the railway and the footbridges between houses. The station square has
no outline in it and is laid by hand. The heights are the elevation tiles of the Geospatial Information Authority of Japan (DEM5A).
The files (seven of PLATEAU, 39 MB, and two tiles) are fetched once into --cache and not kept in git. No textures and no names of
buildings are taken. What the houses look like is told by a survey (scripts/shibuya_survey.py), which says too what is made up.

Three junctions are scrambles: the cars have their phases, then all of them stand and the people cross in every direction. Where the
stripes and the diagonals lie is after the map, how long each phase lasts is made up. センター街 belongs to the people for most of the day; the
video was taken in the hours when cars may drive in, and so it is here.

Map data (c) OpenStreetMap contributors, ODbL 1.0. Buildings, road surfaces, viaduct and bridges: 国土交通省 PLATEAU（3D都市モデル 東京都渋谷区
2025年度）を加工して作成. Heights: 国土地理院 標高タイル（基盤地図情報数値標高モデル）を加工して作成.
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
from scripts import export_asakusa as A  # noqa: E402
from scripts import export_ginza as G  # noqa: E402
from scripts import export_roppongi as P  # noqa: E402
from scripts import shibuya_survey as V  # noqa: E402
from scripts.export_akasaka import Line, arc, strip  # noqa: E402
from scripts.export_marunouchi import arrows  # noqa: E402
from scripts.export_town import export_town, r2, trace_shapes  # noqa: E402

VERSION, SEED = "v1", 8606
G.ORIGIN = (35.6602, 139.6990)        # latitude, longitude of the plan's (0, 0)
G.BOX = P.BOX = BOX = (-260.0, -200.0, 280.0, 200.0)  # west, south, east, north [m]: what is drawn in full
G.PLATEAU = ("https://assets.cms.plateau.reearth.io/assets/fd/21cbf7-ee57-42bb-a445-ea9c46f8c1b3/"
             "13113_shibuya-ku_pref_2025_citygml_1_op/udx/")
P.TILE = ((29099, 29100), 12905)      # columns and row of the elevation tiles
SHEETS = ("53393595", "53393596", "53393585", "53393586")      # the streets are in the first two, the bridges in the second
RES, KMH = G.RES, 1 / 3.6

# The streets: the ways of the map one after another, turned round where the number is negative. Then how far they go on beyond
# their outermost junctions (m).
STREETS = {
    "jingu": (([-1134562281, -1382159336, -260252968, -261815523, -691240265],), 0, 92),
    "south_out": (([1033129755, 31610468, 1109680532, 375676167, 310155101],), 0, 96),
    "south_in": (([1414217947, 265139656, 1143863679, 215955234, 1143863680, 1134562284, 1391289379, 376162311, 1156909226],), 96, 0),
    "dogen": (([-907042282, -1256602979, -907042281, -1112568721, -1112568722, -1035760830, -1134562287, -1298036686, -1110356210,
                1106270530, 1298036687, 1134562285, 1109680533, 23334685, 1134562282],), 190, 0),
    "oyama": (([1134562280, 1071930092, 1071930093, 213526440],), 0, 128),
    "bunka": (([153108795, 1035760831, 1134562286, 1112568718],), 48, 0),
    "ino": (([202129903, 1561126437],), 0, 112),
    "ikea": (([1560851970],), 0, 0),
    "center": (([87250185, 542478931],), 0, 0),
    "center_w": (([48391641, 1154117302],), 84, 0),
    "yoko": (([31610459, 1462471072],), 0, 0),
    "udagawa": (([1560867937],), 0, 0),
    "uda_s": (([95633645],), 0, 0),
    "koen": (([-976275941],), 0, 82)}
NODES = {"X": ("dogen", "jingu", "oyama", "south_out", "south_in", "center"), "I": ("jingu", "ino"), "N": ("jingu", "koen"), "K": ("ino", "ikea"),
         "C": ("center", "ikea"), "M": ("center", "yoko", "center_w"), "S": ("ino", "yoko"), "U": ("ino", "udagawa"), "V": ("udagawa", "uda_s"),
         "W": ("center_w", "uda_s"), "B": ("bunka", "uda_s"), "E": ("bunka", "yoko"), "D": ("dogen", "bunka")}
LIGHTS = {"X", "I", "N", "D", "B", "E"}
SCRAMBLE = {"X": {"jingu": 0, "south_out": 0, "south_in": 0, "dogen": 1, "oyama": 1, "center": 1}, "I": {}, "N": {"jingu": 0, "koen": 1}, "D": {"dogen": 0, "bunka": 1}}
# where the middle of a junction is taken where the lines of the map meet at its edge, and the width of what is not a street but part of a wide place
PLACE = {"X": (134.0, -78.0), "I": (165.6, 29.5), "N": (164.7, 103.5), "D": (36.0, -76.5), "E": (-62.0, -20.8), "V": (-94.5, 90.5)}
WIDE = {"south_out": 7.4, "south_in": 5.0, "udagawa": 6.4}
REACH = {"center": 14.0, "ikea": 11.0, "yoko": 11.0, "center_w": 12.0, "uda_s": 11.0, "ino": 20.0, "bunka": 20.0, "dogen": 24.0, "jingu": 28.0, "oyama": 32.0}      # m: how far off the houses of a street stand at most


def read_roads(path):
    return G.read_roads(path)         # (named here, so that the worker processes have this file's BOX and ORIGIN)


def read_buildings(path):
    return G.read_buildings(path)


def spec(k, w):
    """The cross-section of a block whose carriageway is w wide."""
    def two(lanes, lane, walk, v, center="none", median=0.0):
        side = max(0.25, w / 2 - lanes * lane - median / 2)
        return RoadSpec("main", lane, side, walk, v * KMH, center, "lane" if side > 0.9 else "none", lanes=lanes, median=median)

    def one(kind, lane, walk, v, lanes=1):
        return RoadSpec(kind, lane, max(0.2, (w - lanes * lane) / 2), walk, v * KMH, "none", "none", oneway=True, lanes=lanes)
    return {"jingu": lambda: two(2, 3.1, 4.0, 40, "yellow"), "dogen": lambda: two(2, 3.1, 4.0, 40, "yellow"), "oyama": lambda: two(2, 3.1, 4.0, 40, "yellow"),
            "bunka": lambda: two(1, 3.2, 3.5, 30, "yellow"), "koen": lambda: two(1, 3.2, 3.0, 30, "yellow"),
            "south_out": lambda: one("main", 3.1, 3.0, 40, 2), "south_in": lambda: one("main", 3.2, 3.0, 40),
            "ino": lambda: one("street", 3.4, 3.0, 30), "udagawa": lambda: one("street", 3.4, 2.0, 20)}.get(k, lambda: one("residential", 3.2, 0.0, 20))()


class Valley(Town):
    @staticmethod
    def _size_junction(J, wo, specs=None):
        """The streets meet here at sharp angles, and the junctions lie close together: no larger than what is there."""
        Town._size_junction(J, wo, specs)
        J.radius = min(J.radius, V.RADIUS.get(getattr(J, "id", None), 24.0))

    def _make_pockets(self):
        """No lanes for turning right that are not there."""

    def _make_yields(self):
        """The scramble crossings: the cars have their phases, and then all of them stand while the people cross in every direction."""
        for n, group in SCRAMBLE.items():
            J = self.junctions[self.index[n]]
            J.groups = [group.get(self.names[a["road"]], 0) for a in J.arms]
            J.scramble, J.phases = True, max(J.groups) + 2
            for arm, g in zip(J.arms, J.groups):
                for lid in arm["ins"]:
                    self.lanes[lid].signal = (J.id, g)
        super()._make_yields()

    def _make_diagonals(self, J):
        """Painted as the map has them (V.DIAGONALS), not both at every one."""


def network(osm, road):
    nodes, blocks = P.network(osm, road, STREETS, NODES, {})
    for b in blocks:
        b["w"] = WIDE.get(b["street"], b["w"])
    for n, p in PLACE.items():
        nodes[n] = np.array(p)
        for b in blocks:
            for i, e in ((0, b["a"]), (-1, b["b"])):
                if e == n:
                    b["pts"][i] = p
                    b["p"] = Line(b["pts"]).at(np.arange(0, arc(b["pts"])[-1], 1.0))
    for street, n, far in V.EASE:     # the line of the map jumps to the junction in small steps: straight from there on
        for b in blocks:
            if b["street"] == street and n in (b["a"], b["b"]):
                b["pts"] = np.array([p for i, p in enumerate(b["pts"]) if i in (0, len(b["pts"]) - 1) or math.dist(p, nodes[n]) > far])
                b["p"] = Line(b["pts"]).at(np.arange(0, arc(b["pts"])[-1], 1.0))
    return nodes, blocks


def town_of(nodes, blocks):
    cfg = town_config()
    index = {n: i for i, n in enumerate(nodes)}
    V.RADIUS = {index[n]: r for n, r in V.RADII.items()}
    roads = [(index[b["a"]], index[b["b"]], b["pts"], spec(b["street"], b["w"])) for b in blocks]
    Valley.index, Valley.names = index, [b["street"] for b in blocks]
    t = Valley.from_graph(SEED, cfg, [nodes[n] for n in nodes], roads, {index[n] for n in LIGHTS}, [], name=f"shibuya_{VERSION}", zebras=P.zebras(blocks, V))
    t.max_vehicle_dims, t.extra_lots, t.trees = (6.0, 2.0), False, []
    return t


# ---------------------------------------------------------------------- the ground
def read_bridges(path):
    """What stands on the ground or over it in the model as a bridge: [triangles as (3, 3) arrays] for each."""
    out = []
    with gzip.open(path) as f:
        for _, el in ET.iterparse(f, events=("end",)):
            t = G.local(el.tag)
            if t == "appearanceMember":
                el.clear()
            if t != "Bridge":
                continue
            q = {r.tobytes(): r for c in el.iter() if G.local(c.tag).endswith("Surface") and not G.local(c.tag).startswith("lod") for r in G.rings(c)}
            el.clear()
            p = np.concatenate([*q.values()]) if q else None
            if p is not None and p[:, 0].max() > BOX[0] and p[:, 0].min() < BOX[2] and p[:, 1].max() > BOX[1] and p[:, 1].min() < BOX[3]:
                out.append([*q.values()])
    return out


def read_towers(path):
    """What stands high round the box: simple outlines for the skyline, with the height of their foot above the sea."""
    x0, y0, x1, y1 = BOX
    out, G.BOX = [], (-1000, -1100, 1200, 900)
    found, G.BOX = G.read_buildings(path), BOX      # (the process may read another file after this one)
    for b in found:
        h, (x, y) = b["h"] or b["z1"] - b["z0"], b["ring"][:, :2].mean(0)
        p = G.simple(b["ring"], 1.5) if h > (7 if x0 - 110 < x < x1 + 110 and y0 - 110 < y < y1 + 110 else 18 if x0 - 220 < x < x1 + 220 and y0 - 220 < y < y1 + 220 else 34) else None
        if p is not None and not (x0 - 5 < x < x1 + 5 and y0 - 5 < y < y1 + 5):
            out.append({"p": r2(p), "h": round(h, 1), "floors": b["floors"], "z0": b["z0"]})
    return out


def read_all(cache):
    """(houses, areas of the streets, bridges, far houses): every file is read by a process of its own."""
    b, t, r = [G.fetch(f"bldg/{m}_bldg", cache) for m in SHEETS], [G.fetch(f"tran/{m}_tran", cache) for m in SHEETS[:2]], G.fetch(f"brid/{SHEETS[1]}_brid", cache)
    with cf.ProcessPoolExecutor(6) as ex:
        far, houses, areas, over = [ex.submit(read_towers, p) for p in b], [ex.submit(read_buildings, p) for p in b], [ex.submit(read_roads, p) for p in t], ex.submit(read_bridges, r)
        return [x for f in houses for x in f.result()], [x for f in areas for x in f.result()], over.result(), [x for f in far for x in f.result()]


def polygon(p):
    m = G.Mask()
    m.fill(np.asarray(p, float))
    return m.a


def surfaces(areas):
    """Carriageways and sidewalks; an island is a piece of sidewalk (V.ISLES: one that the model does not have)."""
    road, walk = G.Mask(), G.Mask()
    for code, q in areas:
        {"1000": road, "1020": road}.get(code, walk).fill(q)
    road.a = cv2.morphologyEx(road.a, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    for q in V.ISLES:
        m = polygon(q)
        road.a &= 1 - m
        walk.a |= m
    return road, walk


def narrow(road, walk, nodes, blocks):
    """The sides of the streets that people walk in are laid as sidewalks, but for the last metres before the junctions."""
    for name, width in V.NARROW.items():
        for b in (b for b in blocks if b["street"] == name):
            m, c = G.Mask(), G.Mask()
            far = np.min([np.hypot(*(b["p"] - nodes[n]).T) for n in (b["a"], b["b"]) if isinstance(n, str)], 0)
            strip(m, b["p"][far > 8.5], b["w"] + 1.5)
            strip(c, b["p"], width)
            side = m.a & road.a & (1 - c.a)
            road.a &= 1 - side
            walk.a |= side


def side_of(q, p, n):
    """The part of an outline on the side of the line through p that n points to."""
    d, out = (q - p) @ n, []
    for i in range(len(q)):
        j = (i + 1) % len(q)
        if d[i] >= 0:
            out.append(q[i])
        if (d[i] >= 0) != (d[j] >= 0):
            out.append(q[i] + (q[j] - q[i]) * d[i] / (d[i] - d[j]))
    return np.array(out)


def split(found, way):
    """V.SPLIT: one house of the model that is several fronts on the street, cut across the street."""
    for k, e, s, cuts, heights in V.SPLIT:
        side = 1 if e == "L" else -1
        f = [(P.frontage(way[k], b["ring"][:, :2], side, REACH[k]), i) for i, b in enumerate(found)]
        i = min(((max(f[0] - s, s - f[1], 0) * 2 + f[2]), i) for f, i in f if f)[1]
        b, rest = found.pop(i), []
        q = b["ring"][:, :2]
        for c, h in zip((*cuts, None), heights):
            if c is None:
                part = q
            else:
                part, q = side_of(q, way[k].at(c), -way[k].u(c)), side_of(q, way[k].at(c), way[k].u(c))
            rest.append({**b, "ring": np.c_[part, np.zeros(len(part))], "h": h, "floors": 0, "roofs": []})
        found[i:i] = rest
    return found


def stripes(road, p, q, half, on=0.45, step=0.9):
    """The stripes of a zebra from p to q, as far as there is a carriageway."""
    p, q = np.array(p, float), np.array(q, float)
    L = math.dist(p, q)
    u = (q - p) / L
    n, out = np.array([-u[1], u[0]]), []
    for t in np.arange(0.3, L, step):
        c = p + u * t
        s = np.arange(-half, half + 0.01, 0.25)
        k = road.at(*(c + n * s[:, None]).T) & road.at(*(c + u * 0.4 + n * s[:, None]).T) & road.at(*(c - u * 0.4 + n * s[:, None]).T)
        if k.sum() > 4:
            a, b = s[k > 0].min(), s[k > 0].max()
            out.append(np.array([c + n * a - u * on / 2, c + n * b - u * on / 2, c + n * b + u * on / 2, c + n * a + u * on / 2]).round(2).tolist())
    return out


def lines_in(way, spans):
    """[x0, y0, x1, y1, half]: pieces of streets as straight lines, for the shaders and the wheels."""
    out = []
    for k, s0, s1, half in spans:
        w = way[k]
        s1 = min(s1, w.L)
        q = cv2.approxPolyDP(w.at(np.arange(s0, s1 + 0.01, 1.0)).astype(np.float32).reshape(-1, 1, 2), 0.35, False).reshape(-1, 2)
        out += [[*r2(a), *r2(b), half, k] for a, b in zip(q, q[1:])]
    return out


def rounded(road, solid, nodes, reach=17.0, r=1.7):
    """At the corners the strips of `narrow` left spikes of pavement; what is thinner than 2 r between two pieces of road goes."""
    disc = lambda q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(q / RES) + 1,) * 2)  # noqa: E731
    near = G.Mask()
    for n in ("C", "M", "W", "K", "S", "U", "V", "B", "E"):
        a = np.linspace(0, 2 * np.pi, 40)
        near.fill(np.array(nodes[n]) + reach * np.stack([np.cos(a), np.sin(a)], 1))
    full = cv2.morphologyEx(road.a, cv2.MORPH_CLOSE, disc(r))
    full = cv2.morphologyEx(full, cv2.MORPH_OPEN, disc(0.9))
    road.a = np.where((near.a > 0) & (solid.a == 0), full, road.a)


def unsigned(data):
    """No 止まれ (sign, line, letters) where these lanes come out: V.OPEN."""
    lanes = data["lane_graph"]["lanes"]
    name = {i: k for k, v in data["streets"].items() for i in v}
    gone = [q for q in data["stop_signs"] if any(name[lanes[q["lane"]]["road"]] == k and lanes[q["lane"]]["to"] == data["nodes"][n] for k, n in V.OPEN)]
    assert len(gone) == len(V.OPEN)
    data["stop_signs"] = [q for q in data["stop_signs"] if q not in gone]
    for q in gone:
        p = np.array(lanes[q["lane"]]["pts"][-2:])
        u = (p[1] - p[0]) / np.hypot(*(p[1] - p[0]))
        at = lambda m: (np.array(m) - p[1]) @ np.array([[u[0], -u[1]], [u[1], u[0]]])  # noqa: E731,B023  (along the lane, to its left)
        data["markings"] = [m for m in data["markings"] if not ((np.abs(at(m)[:, 0] + 1.5) < 7.5).all() and (np.abs(at(m)[:, 1]) < 4).all())]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "plateau"))
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "towns"))
    a = ap.parse_args()
    found, areas, over, far = read_all(a.cache)
    road, walk = surfaces(areas)
    with open(os.path.join(ROOT, "data", "osm", "osm_shibuya.json")) as f:
        osm = json.load(f)
    nodes, blocks = network(osm, road)
    for b in blocks:                  # hairline gaps between the sheets, and crossings laid like a sidewalk, are road
        if b["street"] not in ("south_in", "south_out"):
            strip(road, b["p"], b["w"] - 0.8)
    high = P.Heights(a.cache)
    land, _ = P.ground(high, nodes, blocks, lambda b: 3.0 if b["w"] > 9 else 1.0)
    found = [b for b in found if math.dist(b["ring"][:, :2].mean(0), V.OVERPASS) > 4]      # the bridge between two houses is drawn as one
    keep = road.a.copy()
    found = G.clear(found, road, blocks)
    road.a = keep
    way = P.ways(blocks)
    found = split(found, way)
    narrow(road, walk, nodes, blocks)
    solid = G.Mask()
    for b in found:
        solid.fill(b["ring"][:, :2])
    rounded(road, solid, nodes)
    for q in V.PLAZA:                 # the station square has no outline in the model: paved like a sidewalk, but for the houses on it
        walk.a |= polygon(q) & (1 - road.a) & (1 - solid.a)
    town = town_of(nodes, blocks)
    arrows(town)
    walk.a = cv2.morphologyEx(road.a | walk.a, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & (1 - road.a)
    data = export_town(town)
    P.trim_lines(data, keep=True)
    was, names = road.a.copy(), list(nodes)
    for c in data["lane_graph"]["conns"]:      # no pavement within TURN of the way round a corner without a light: cars cut it a little
        strip(road, np.array(c["pts"]), 2 * V.TURN.get(names[c["junction"]], V.CLEAR))
    for q in data["lane_graph"]["lanes"]:
        strip(road, np.array(q["pts"]), 2 * V.CLEAR)
    road.a = was | road.a & (1 - solid.a)
    walk.a &= 1 - road.a
    for n, phase, was, pole, head in V.LIGHTS:
        h = min((h for h in data["signals"] if h["phase"] == phase), key=lambda h: math.dist(h["head"][:2], was))
        assert math.dist(h["head"][:2], was) < 1.5, n
        h["pole"][:2], h["head"][:2] = map(list, (pole, head))
    data["crosswalks"] = [q for q in data["crosswalks"] if all(math.dist(np.mean(q, 0), nodes[n]) > r + 9 for n, r in V.RADII.items() if n in V.PAINTED)]
    for q in [q for l in V.PAINTED.values() for q in l]:
        data["crosswalks"] += stripes(road, *q)
    R, pad = Raster(BOX, RES), int(20 / RES)
    cut = lambda m: m[pad:pad + R.H, pad:pad + R.W]  # noqa: E731
    data["surfaces"] = {"road": trace_shapes(cut(road.a), R, 4.0), "sidewalk": trace_shapes(cut(walk.a), R, 2.0)}
    A.NARROW = V.NARROW
    A.straighten(data["surfaces"], blocks)
    data["bbox"], data["origin"], data["far_town"] = list(BOX), [0.0, 0.0], False
    data["terrain"] = land
    data["source"] = {"osm": "data/osm/osm_shibuya.json", "plateau": "13113 渋谷区 2025", "heights": "国土地理院 標高タイル DEM5A", "survey": "scripts/shibuya_survey.py"}
    data["attribution"] = "© OpenStreetMap contributors (ODbL) / 国土交通省 PLATEAU・国土地理院 標高タイル を加工して作成"
    data["streets"] = {k: [i for i, b in enumerate(blocks) if b["street"] == k] for k in STREETS}
    data["nodes"] = {n: i for i, n in enumerate(nodes) if isinstance(n, str)}
    unsigned(data)
    data["flush"] = [q[:5] for q in lines_in(way, V.FLUSH)]
    for k, s in V.CROSSES:
        p, t = way[k].at(s), way[k].at(s + .5) - way[k].at(s - .5)
        t = t / np.hypot(*t)
        n = np.array([-t[1], t[0]])
        for u, v in ((t, n), (n, t)):
            data["markings"].append(r2([p + u * a + v * b for a, b in ((-.75, -.075), (.75, -.075), (.75, .075), (-.75, .075))]))
    blds = G.buildings(found, road, walk)
    z0 = [round(b["z0"] - land["low"], 2) for b in found if (p := G.simple(b["ring"], 0.22)) is not None and b["h"] >= 2.2 and abs(cv2.contourArea(p)) >= 6]
    assert len(z0) == len(blds)
    look = P.looks(blds, way, V, REACH)
    solid = G.Mask()
    for b in blds:
        solid.fill(b["p"])
    for q in (road.a, walk.a):
        solid.a |= q
    x0, y0, x1, y1 = BOX
    trees = [[x, y, k, h] for x, y, k, h in V.TREES]
    trees += [[*r2(t), *V.tree(*t)] for t in (G.xy(e["lat"], e["lon"]) for e in osm["elements"] if e["type"] == "node" and e.get("tags", {}).get("natural") == "tree") if x0 < t[0] < x1 and y0 < t[1] < y1 and not road.at(*t)]
    for t in far:
        t["z0"] = round(t["z0"] - land["low"], 1)
    data["shibuya"] = {
        "looks": look, "z0": z0, "things": P.things(road, way, V), "rows": P.rows(road, way, nodes, blds, V, lambda n, kind: V.RADII.get(n, 10.0) + 4), "trees": trees, "towers": far,
        "bridges": [[[[round(float(v), 2) for v in (x, y, z - land["low"])] for x, y, z in t] for t in b] for b in over], "bricks": lines_in(way, V.BRICKS),
        "tint": V.TINT, "isles": [r2(q) for q in V.ISLES], "plaza": [r2(q) for q in V.PLAZA], "dog": list(V.DOG), "green": [list(q) for q in V.GREEN], "far": P.yonder(high, land["low"]), "ways": {k: r2(w.at(np.arange(0, w.L, 2.0))) for k, w in way.items()}}
    minor = {l["id"]: V.WAIT[k] for k in V.WAIT for l in data["lane_graph"]["lanes"] if l["road"] in data["streets"][k]}
    for c in data["lane_graph"]["conns"]:     # who gives way there waits before the bend, not in it
        if c["from"] in minor and c.get("wait"):
            c["wait"] = min(c["wait"], minor[c["from"]])
    lanes, name = data["lane_graph"]["lanes"], {i: k for k, v in data["streets"].items() for i in v}
    for J in data["junctions"]:               # read by web/src/traffic.js
        out = {lanes[c["from"]]["road"] for c in data["lane_graph"]["conns"] if c["junction"] == J["id"] and name[lanes[c["from"]]["road"]] in V.SIDE}
        if out and not J["signalized"]:
            J["minor"] = sorted(out)
        if J["id"] in {data["nodes"][n] for n in V.CORNERS}:      # streets that are not driven here leave there too: a turn, not a bend
            J["arms"] = max(3, J["arms"])
        if J["id"] in {data["nodes"][n] for n in SCRAMBLE}:
            J["scramble"] = True
        if J["signalized"]:                   # long enough for those on foot over the widest street, at the scrambles from corner to corner
            half = max(R["half_width"] for R in data["roads"] if J["id"] in (R["a"], R["b"]))
            J["green"] = round(V.GREEN_TIME.get(next((n for n in SCRAMBLE if data["nodes"][n] == J["id"]), None)) or max(J["green"], min(27, 5 + 2 * half / 1.35)), 1)
    raw = G.pack(blds)
    path = os.path.join(a.out, f"town_shibuya_{VERSION}.json")
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(a.out, f"shibuya_{VERSION}.bin"), "wb") as f:
        f.write(raw)
    s = {k: 0.0 for k in STREETS}
    for b in blocks:
        L, g = arc(b["pts"])[-1], np.gradient(b["z"])
        print(f"{b['street']:9} {str(b['a']):20} -> {str(b['b']):20} {L:6.1f} m, {b['w']:.1f} m wide, from s = {s[b['street']]:.0f}, {b['z'][0]:.1f} -> {b['z'][-1]:.1f} m, slope {100 * g.min():.1f} .. {100 * g.max():.1f} %")
        s[b["street"]] += L
    for n in NODES:
        print(n, r2(nodes[n]), f"r = {town.junctions[data['nodes'][n]].radius:.1f}", end="; ")
    print("\n", len(nodes), "junctions,", len(blocks), "blocks,", len(blds), "buildings,", len(look), "of them surveyed,", len(trees), "trees,", len(far), "far off,", len(over), "bridges,", len(raw), "+", os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
