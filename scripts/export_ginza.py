#!/usr/bin/env python3
"""Ginza (銀座, Chuo, Tokyo): the back streets on both sides of 中央通り for KeiSim Next (web/next, ?place=ginza).

    uv run scripts/export_ginza.py            # -> web/towns/town_ginza_v1.json and web/towns/ginza_v1.bin

Seven streets from north-east to south-west (ソニー通り .. 三原通り) and three across them (みゆき通り, 交詢社通り, 花椿通り):
one-way streets of a single lane, and 中央通り with two lanes each way and its signals. Which street goes where, and in
which direction, is OpenStreetMap's (data/osm/osm_ginza.json). Everything that is measured is PLATEAU's, the 3D city model
of the Ministry of Land, Infrastructure, Transport and Tourism (中央区 2025, CityGML): the outlines of the carriageways and
the sidewalks, the middle and the width of every block of a street, and the buildings with their outline, their height, the
steps of their roofs, their storeys and what they are used for. The four files (bldg and tran of the meshes 53394600 and
53394601, 54 MB) are fetched once into --cache and not kept in git. No textures and no names of buildings are taken.

The JSON is a keisim-town (lanes, signals, paint) with the real outlines as its surfaces. The .bin is gzip: a JSON line
about the buildings, then their int16 values (decimetres; see pack()).
Map data (c) OpenStreetMap contributors, ODbL 1.0. Buildings and road surfaces: 国土交通省 PLATEAU（3D都市モデル 東京都中央区 2025年度）を加工して作成.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import math
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from keisim.realworld import town_config  # noqa: E402
from keisim.roadnet import Raster, RoadSpec, Town  # noqa: E402
from scripts.export_town import export_town, r2, trace_shapes  # noqa: E402

VERSION, SEED = "v1", 8104
ORIGIN = (35.6714, 139.7645)          # latitude, longitude of the plan's (0, 0)
PLATEAU = ("https://assets.cms.plateau.reearth.io/assets/93/1f058b-e06b-445c-ae62-2e02cdf72849/"
           "13102_chuo-ku_pref_2025_citygml_1_op/udx/")
SHEETS = ("bldg/53394600_bldg", "bldg/53394601_bldg", "tran/53394600_tran", "tran/53394601_tran")
BOX = (-430.0, -500.0, 330.0, 270.0)  # west, south, east, north [m]: what is drawn
RES = 0.1                             # m per pixel of the surfaces

# the streets in the direction of their traffic: the ways of the map, and the kind of road
KMH = 1 / 3.6
ALONG = {                             # north-east <-> south-west
    "sony": ([39521243, 240595364], "lane"), "namiki": ([27695604], "street"), "gobangai": ([39521608, 240595362], "lane"),
    "suzuran": ([240595360], "lane"), "chuo": ([196380141, 1090618166, 1026056857], "avenue"), "shigaraki": ([97685619], "lane"),
    "mihara": ([904911911, 97685728], "street")}
ACROSS = {                            # north-west <-> south-east
    "miyuki": ([660991124, 680788592], "street"), "kojunsha": ([39629550], "street"),
    "hanatsubaki": ([240595361, 97685754], "street")}
MISSING = {("shigaraki", "miyuki")}   # a building stands there
SIGNALS = {("chuo", "miyuki"), ("chuo", "kojunsha"), ("chuo", "hanatsubaki"), ("mihara", "miyuki")}
ARM = 46.0                            # m: how far the streets go on beyond the outermost junctions


def xy(lat, lon):
    a, e2, p = 6378137.0, 0.00669438, math.radians(ORIGIN[0])
    w = 1 - e2 * math.sin(p) ** 2
    return ((np.asarray(lon) - ORIGIN[1]) * math.pi / 180 * a / math.sqrt(w) * math.cos(p),
            (np.asarray(lat) - ORIGIN[0]) * math.pi / 180 * a * (1 - e2) / w ** 1.5)


# ---------------------------------------------------------------------- PLATEAU
def fetch(name, cache):
    path = os.path.join(cache, os.path.basename(name) + "_6697_op.gml.gz")
    if not os.path.exists(path):
        os.makedirs(cache, exist_ok=True)
        req = urllib.request.Request(PLATEAU + name + "_6697_op.gml", headers={"User-Agent": "map-import/1.0", "Accept-Encoding": "gzip"})
        with urllib.request.urlopen(req, timeout=300) as r:
            raw = r.read()
        with open(path, "wb") as f:
            f.write(raw if raw[:2] == b"\x1f\x8b" else gzip.compress(raw))
    return path


def local(tag):
    return tag.rsplit("}", 1)[-1]


def rings(el):
    """The outer rings of all polygons in el: arrays of x, y, z [m]."""
    out = []
    for p in el.iter():
        if local(p.tag) != "Polygon":
            continue
        for e in p:
            if local(e.tag) == "exterior":
                q = next(q for q in e.iter() if local(q.tag) == "posList")
                v = np.array(q.text.split(), float).reshape(-1, 3)
                x, y = xy(v[:, 0], v[:, 1])
                out.append(np.stack([x, y, v[:, 2]], 1)[:-1])
    return out


def near(q, pad=0.0):
    return q[:, 0].max() > BOX[0] - pad and q[:, 0].min() < BOX[2] + pad and q[:, 1].max() > BOX[1] - pad and q[:, 1].min() < BOX[3] + pad


def read_roads(path):
    """[(function code, ring)]: 1000 carriageway, 1020 junction, 2000 sidewalk, 3000 island."""
    out = []
    with gzip.open(path) as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if local(el.tag) in ("TrafficArea", "AuxiliaryTrafficArea"):
                code = next((c.text for c in el if local(c.tag) == "function"), None)
                for c in el:
                    if local(c.tag) == "lod2MultiSurface":
                        out += [(code, q) for q in rings(c) if near(q)]
            elif local(el.tag) == "cityObjectMember":
                el.clear()
    return out


def read_buildings(path):
    """[{ring, z0, z1, floors, use, roofs: [ring]}] of the buildings in the box."""
    out = []
    with gzip.open(path) as f:
        for _, el in ET.iterparse(f, events=("end",)):
            t = local(el.tag)
            if t == "appearanceMember":
                el.clear()
            if t != "Building":
                continue
            b = {"roofs": [], "ring": None, "floors": 0, "use": 0, "h": 0.0}
            for c in el.iter():
                k = local(c.tag)
                if k in ("lod0RoofEdge", "lod0FootPrint") and b["ring"] is None:
                    q = rings(c)
                    b["ring"] = max(q, key=lambda r: cv2.contourArea(r[:, :2].astype(np.float32))) if q else None
                elif k == "lod1Solid":
                    z = np.concatenate([r[:, 2] for r in rings(c)])
                    b["z0"], b["z1"] = float(z.min()), float(z.max())
                elif k == "RoofSurface":
                    b["roofs"] += rings(c)
                elif k == "storeysAboveGround" and c.text != "9999":
                    b["floors"] = int(c.text)
                elif k == "detailedUsage":
                    b["use"] = int(c.text)
                elif k == "measuredHeight" and float(c.text) > 0:
                    b["h"] = float(c.text)
            el.clear()
            if b["ring"] is not None and near(b["ring"]) and "z0" in b:
                out.append(b)
    return out


# ---------------------------------------------------------------------- the streets
class Mask:
    """A plan of the box in pixels of RES, row 0 at the north."""

    def __init__(self, pad=20.0, kind=np.uint8):
        self.x0, self.y1 = BOX[0] - pad, BOX[3] + pad
        self.W, self.H = int((BOX[2] - BOX[0] + 2 * pad) / RES), int((BOX[3] - BOX[1] + 2 * pad) / RES)
        self.a = np.zeros((self.H, self.W), kind)

    def fill(self, ring, v=1):
        p = np.stack([(ring[:, 0] - self.x0) / RES - 0.5, (self.y1 - ring[:, 1]) / RES - 0.5], 1)
        cv2.fillPoly(self.a, [np.round(p * 16).astype(np.int32)], v, cv2.LINE_8, 4)

    def at(self, x, y):
        i = np.clip(((np.asarray(x) - self.x0) / RES).astype(int), 0, self.W - 1)
        j = np.clip(((self.y1 - np.asarray(y)) / RES).astype(int), 0, self.H - 1)
        return self.a[j, i]


def polyline(osm, ways):
    nodes = {e["id"]: xy(e["lat"], e["lon"]) for e in osm["elements"] if e["type"] == "node"}
    by = {e["id"]: e for e in osm["elements"] if e["type"] == "way"}
    p = []
    for w in ways:
        q = [nodes[n] for n in by[w]["nodes"]]
        p += q if not p else q[1:]
    return np.array(p)


def cross(p, q):
    """Where two polylines cross: (arc length on p, point), the first one."""
    s = 0.0
    for a, b in zip(p, p[1:]):
        d = b - a
        for c, e in zip(q, q[1:]):
            f = e - c
            den = d[0] * f[1] - d[1] * f[0]
            if abs(den) < 1e-9:
                continue
            g = c - a
            t, u = (g[0] * f[1] - g[1] * f[0]) / den, (g[0] * d[1] - g[1] * d[0]) / den
            if 0 <= t <= 1 and 0 <= u <= 1:
                return s + t * math.hypot(*d), a + t * d
        s += math.hypot(*d)
    return None


def at(p, s):
    c = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    return np.array([np.interp(s, c, p[:, 0]), np.interp(s, c, p[:, 1])])


def middle(road, a, b):
    """The middle line of the carriageway between points a and b on a street of the map: (point, direction, width), a straight
    line through the middles measured across it, away from the junctions at its ends."""
    u = (b - a) / math.hypot(*(b - a))
    n = np.array([-u[1], u[0]])
    L = math.hypot(*(b - a))
    d = np.arange(0.0, 26.0, RES)
    mid, wide = [], []
    for s in np.arange(min(11.0, L * 0.3), max(L - 11.0, L * 0.7), 0.5):
        p = a + u * s
        if not road.at(*p):
            continue
        e = [d[np.argmin(road.at(p[0] + k * n[0] * d, p[1] + k * n[1] * d))] for k in (1, -1)]
        mid.append(p + n * (e[0] - e[1]) / 2)
        wide.append(e[0] + e[1])
    mid, wide = np.array(mid), np.array(wide)
    w = np.median(wide)
    ok = np.abs(wide - w) < 0.4
    m = mid[ok]
    c = m.mean(0)
    v = np.linalg.svd(m - c)[2][0]
    return c, v if v @ u > 0 else -v, float(w)


def network(osm, road):
    """Junction centres and the blocks of the streets between them (a -> b in the direction of the traffic)."""
    line = {k: polyline(osm, w) for k, (w, _) in {**ALONG, **ACROSS}.items()}
    hit = {}
    for a in ALONG:
        for c in ACROSS:
            if (a, c) not in MISSING and (x := cross(line[a], line[c])) is not None:
                hit[a, c] = (x[0], cross(line[c], line[a])[0], x[1])
    nodes, blocks = {}, []
    for k in line:
        mine = sorted((v[0] if k in ALONG else v[1], n) for n, v in hit.items() if k in n)
        ends = [(max(0.0, mine[0][0] - ARM), (k, "from")), *mine, (min(mine[-1][0] + ARM, cum(line[k])), (k, "to"))]
        for (s0, n0), (s1, n1) in zip(ends, ends[1:]):
            if s1 - s0 < 16:          # the street begins or ends at the junction
                continue
            c, v, w = middle(road, at(line[k], s0), at(line[k], s1))
            blocks.append({"street": k, "a": n0, "b": n1, "c": c, "v": v, "w": w, "p": (at(line[k], s0), at(line[k], s1))})
    for n in hit:                     # the point nearest to the middle lines that meet there
        A, y = np.zeros((2, 2)), np.zeros(2)
        for b in blocks:
            if n in (b["a"], b["b"]):
                q = np.eye(2) - np.outer(b["v"], b["v"])
                A, y = A + q, y + q @ b["c"]
        nodes[n] = np.linalg.solve(A, y)
    for b in blocks:
        foot = [b["c"] + b["v"] * (b["v"] @ (p - b["c"])) for p in b["p"]]
        for n, f in zip((b["a"], b["b"]), foot):
            nodes.setdefault(n, f)
        p, q = nodes[b["a"]], nodes[b["b"]]
        L = math.hypot(*(q - p))
        on = [b["c"] + b["v"] * (b["v"] @ (p + (q - p) * s / L - b["c"])) for s in (min(12.0, L * 0.4), max(L - 12.0, L * 0.6))]
        b["pts"] = np.array([p, *on, q])
    return nodes, blocks


def cum(p):
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


def spec(kind, w):
    """The cross-section of a block whose carriageway is w wide."""
    if kind == "avenue":
        return RoadSpec("main", 3.25, w / 2 - 6.5, 6.5, 40 * KMH, "yellow", "lane", lanes=2)
    return RoadSpec("street" if kind == "street" else "residential", 3.5, w / 2 - 1.75, 3.0 if kind == "street" else 0.0, 30 * KMH, "none", "none", oneway=True)


def town_of(nodes, blocks):
    cfg = town_config()
    index = {n: i for i, n in enumerate(nodes)}
    kinds = {k: v[1] for k, v in {**ALONG, **ACROSS}.items()}
    roads = [(index[b["a"]], index[b["b"]], b["pts"], spec(kinds[b["street"]], b["w"])) for b in blocks]
    t = Town.from_graph(SEED, cfg, [nodes[n] for n in nodes], roads, {index[n] for n in SIGNALS}, [], name=f"ginza_{VERSION}")
    t.max_vehicle_dims, t.extra_lots, t.trees = (6.0, 2.0), False, []
    return t


# ---------------------------------------------------------------------- the buildings
def simple(ring, eps):
    p = cv2.approxPolyDP(ring[:, :2].astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    if len(p) < 3:
        return None
    return p[::-1] if cv2.contourArea(p, True) < 0 else p      # in cv2's image axes: counter-clockwise in the plan


def clear(found, road, blocks):
    """Houses and carriageways do not overlap: of a house that reaches over a street of the network only the part beside it is
    kept (none, when it is a bridge between two houses); other passages under a house are closed. Changes both."""
    way = Mask()
    for b in blocks:
        p = np.stack([(b["pts"][:, 0] - way.x0) / RES, (way.y1 - b["pts"][:, 1]) / RES], 1)
        cv2.polylines(way.a, [np.round(p).astype(np.int32)], False, 1, int((b["w"] - 1.2) / RES))
    keep = []
    m = Mask()
    for b in found:
        m.fill(b["ring"])             # only the part of the plan round the house is looked at
        (x0, y0), (x1, y1) = b["ring"][:, :2].min(0), b["ring"][:, :2].max(0)
        i, j = max(0, int((x0 - m.x0) / RES) - 3), max(0, int((m.y1 - y1) / RES) - 3)
        q = np.s_[j:max(0, int((m.y1 - y0) / RES) + 4), i:max(0, int((x1 - m.x0) / RES) + 4)]
        own = m.a[q].copy()
        m.a[q] = 0
        area, on = own.sum() * RES * RES, (own & way.a[q]).sum() * RES * RES
        if on > 0.5 * area:
            continue
        if on > 10:
            c = max(cv2.findContours(own & (1 - road.a[q]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea).reshape(-1, 2)
            b["ring"] = np.stack([m.x0 + (c[:, 0] + i + 0.5) * RES, m.y1 - (c[:, 1] + j + 0.5) * RES, np.zeros(len(c))], 1)
        elif on < 0.1 and (own & road.a[q]).sum() * RES * RES > 30:
            road.a[q][own > 0] = 0
        keep.append(b)
    return keep


def buildings(found, road, walk):
    """Outlines counter-clockwise with, for each side, how high the house stands there, how much of that a neighbour covers and
    whether it looks at public ground; and the parts of the roof with, for each side, the level below which something hides it."""
    out = []
    tops = Mask(kind=np.uint16)       # what is built, height [dm]
    for b in found:
        b["h"] = b["h"] or b["z1"] - b["z0"]
        b["steps"] = sorted(((float(q[:, 2].mean()) - b["z0"], q) for q in b["roofs"] if cv2.contourArea(q[:, :2].astype(np.float32)) > 3), key=lambda s: s[0])
        tops.fill(b["ring"], int(b["h"] * 10))
        for z, q in b["steps"]:
            if z > 1.5:
                tops.fill(q, int(z * 10))
    for b in found:
        p = simple(b["ring"], 0.22)
        if p is None or b["h"] < 2.2 or abs(cv2.contourArea(p)) < 6:
            continue
        sides = []
        for a, c in zip(p, np.roll(p, -1, 0)):
            d = c - a
            L = math.hypot(*d)
            n = np.array([d[1], -d[0]]) / max(L, 1e-6)
            s = a + d * np.linspace(0.08, 0.92, max(3, int(L)))[:, None]
            own = float(np.median(tops.at(*(s - n * 0.9).T))) / 10
            other = float(np.median(np.minimum(tops.at(*(s + n * 0.7).T), tops.at(*(s + n * 1.5).T)))) / 10
            front = float(np.mean([(road.at(*(s + n * o).T) | walk.at(*(s + n * o).T)) for o in (1.0, 2.2)]))
            sides.append((own if own > 2 else b["h"], other, front > 0.4))
        e = p - np.roll(p, -1, 0)
        roofs = []
        for z, q in b["steps"]:
            r = simple(q, 0.3) if z > 2 else None
            if r is None:
                continue
            low = []
            for a, c in zip(r, np.roll(r, -1, 0)):
                d = c - a
                n = np.array([d[1], -d[0]]) / max(math.hypot(*d), 1e-6)
                s = a + d * np.array([0.15, 0.5, 0.85])[:, None] + n * 0.45
                t = tops.at(*s.T) / 10
                for i, w in enumerate(s):
                    if cv2.pointPolygonTest(p.reshape(-1, 1, 2), (float(w[0]), float(w[1])), False) < 0:
                        u = np.clip(((w - p) * -e).sum(1) / (e * e).sum(1), 0, 1)
                        t[i] = max(t[i], sides[int(np.argmin(np.hypot(*(w - p + e * u[:, None]).T)))][0])
                low.append(float(np.median(t)))
            roofs.append((z, r, low))
        out.append({"p": p, "h": b["h"], "floors": b["floors"], "use": b["use"], "sides": sides, "roofs": roofs})
    return out


def pack(blds):
    """One JSON line {count, unit}, then int16: for each building n, height, storeys, use, number of roof parts; n times x, y, height
    of the house at the side that starts there, height of the neighbour, 1 at public ground; for each roof part m, height,
    m times x, y, level below which the side that starts there is hidden."""
    v = []
    q = lambda x: int(round(x * 10))  # noqa: E731
    for b in blds:
        v += [len(b["p"]), q(b["h"]), b["floors"], b["use"], len(b["roofs"])]
        for (x, y), (own, other, front) in zip(b["p"], b["sides"]):
            v += [q(x), q(y), q(own), q(other), int(front)]
        for z, r, low in b["roofs"]:
            v += [len(r), q(z)]
            for (x, y), w in zip(r, low):
                v += [q(x), q(y), q(w)]
    head = json.dumps({"format": "keisim-blocks", "version": 1, "count": len(blds), "unit": 0.1}).encode() + b"\n"
    return gzip.compress(head + np.array(v, "<i2").tobytes(), 9, mtime=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "plateau"))
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "towns"))
    a = ap.parse_args()
    paths = [fetch(s, a.cache) for s in SHEETS]
    with cf.ProcessPoolExecutor(4) as ex:
        found = [f for r in ex.map(read_buildings, paths[:2]) for f in r]
        areas = [f for r in ex.map(read_roads, paths[2:]) for f in r]
    road, walk = Mask(), Mask()
    for code, q in areas:
        (road if code in ("1000", "1020") else walk).fill(q)
    k = np.ones((5, 5), np.uint8)
    road.a = cv2.morphologyEx(road.a, cv2.MORPH_CLOSE, k)
    with open(os.path.join(ROOT, "data", "osm", "osm_ginza.json")) as f:
        nodes, blocks = network(json.load(f), road)
    found = clear(found, road, blocks)
    walk.a = cv2.morphologyEx(road.a | walk.a, cv2.MORPH_CLOSE, k) & (1 - road.a)
    town = town_of(nodes, blocks)
    data = export_town(town)
    R = Raster(BOX, RES)
    pad = int(20 / RES)
    cut = lambda m: m[pad:pad + R.H, pad:pad + R.W]  # noqa: E731
    data["surfaces"] = {"road": trace_shapes(cut(road.a), R, 4.0), "sidewalk": trace_shapes(cut(walk.a), R, 2.0)}
    data["bbox"], data["origin"], data["far_town"] = list(BOX), [0.0, 0.0], False
    data["source"] = {"osm": "data/osm/osm_ginza.json", "plateau": "13102 中央区 2025"}
    data["attribution"] = "© OpenStreetMap contributors (ODbL) / 国土交通省 PLATEAU を加工して作成"
    names = list(nodes)
    data["streets"] = {k: [i for i, b in enumerate(blocks) if b["street"] == k] for k in {**ALONG, **ACROSS}}
    blds = buildings(found, road, walk)
    raw = pack(blds)
    with open(os.path.join(a.out, f"town_ginza_{VERSION}.json"), "w") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(a.out, f"ginza_{VERSION}.bin"), "wb") as f:
        f.write(raw)
    for b in blocks:
        print(f"{b['street']:11} {'/'.join(b['a']):22} -> {'/'.join(b['b']):22} {cum(b['pts']):6.1f} m, {b['w']:.1f} m wide")
    print(len(names), "junctions,", len(blocks), "blocks,", len(blds), "buildings,", len(raw), "bytes")


if __name__ == "__main__":
    main()
