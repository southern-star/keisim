#!/usr/bin/env python3
"""六本木 (Minato, Tokyo): the slopes round 六本木ヒルズ for KeiSim Next (web/next, ?place=roppongi).

    uv run scripts/export_roppongi.py         # -> web/towns/town_roppongi_v1.json and web/towns/roppongi_v1.bin

六本木通り under the expressway, テレビ朝日通り, けやき坂, 芋洗坂 and 饂飩坂, 外苑東通り, and the back street between them. Unlike the
other towns this one is not flat: it lies between 14 and 32 m above the sea, and 饂飩坂 rises by up to 12 %.

Which street goes where, and in which direction, is OpenStreetMap's (data/osm/osm_roppongi.json). What is measured is PLATEAU's,
the 3D city model of the Ministry of Land, Infrastructure, Transport and Tourism (港区 2025, CityGML), read as
scripts/export_ginza.py reads it: carriageways, sidewalks, islands, the middle of the streets and the buildings. The model has no
surface for けやき坂, 桜坂 and テレビ朝日通り: those are drawn along the lines of the map, as wide as the houses leave room for. The
heights are the elevation tiles of the Geospatial Information Authority of Japan (DEM5A, a laser survey, one value every 4 m),
smoothed along the streets and level across them. The files (four of PLATEAU, 24 MB, and two tiles) are fetched once into --cache
and not kept in git. No textures and no names of buildings are taken. What the houses look like is told by a survey of driving
videos (scripts/roppongi_survey.py), which says too what is made up.

Map data (c) OpenStreetMap contributors, ODbL 1.0. Buildings and road surfaces: 国土交通省 PLATEAU（3D都市モデル 東京都港区 2025年度）を加工して作成.
Heights: 国土地理院 標高タイル（基盤地図情報数値標高モデル）を加工して作成.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import json
import math
import os
import sys
import urllib.request

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from keisim.realworld import town_config  # noqa: E402
from keisim.roadnet import Raster, RoadSpec, Town  # noqa: E402
from scripts import export_ginza as G  # noqa: E402
from scripts.export_akasaka import Line, arc, middle, strip  # noqa: E402
from scripts.export_marunouchi import along, arrows, disc, hatch  # noqa: E402
from scripts.export_town import export_town, r2, trace_shapes  # noqa: E402
from scripts import roppongi_survey as V  # noqa: E402

VERSION, SEED = "v1", 8412
G.ORIGIN = (35.6612, 139.7306)        # latitude, longitude of the plan's (0, 0)
G.BOX = BOX = (-340.0, -290.0, 330.0, 330.0)  # west, south, east, north [m]: what is drawn in full
G.PLATEAU = ("https://assets.cms.plateau.reearth.io/assets/ea/d75459-6d62-4a1f-8081-317603bd5f8d/"
             "13103_minato-ku_pref_2025_citygml_1_op/udx/")
SHEETS = ("53393598", "53393588")
TILES = "https://cyberjapandata.gsi.go.jp/xyz/dem5a_png/15/{}/{}.png"
TILE = ((29102, 29103), 12905)        # columns and row of the elevation tiles
RES, KMH = G.RES, 1 / 3.6

# The streets: the ways of the map one after another, turned round where the number is negative, or (way, from, to) for some of its
# points; two lists: the two carriageways, whose middle is taken. Then how far they go on beyond their outermost junctions (m).
STREETS = {
    "roppongi": (([-0, 934621076, 927004516, 271979227, 927004519, 271979229, 888162706, 257223007, 888162704],
                  [261065069, 888162707, 888162702, 257223006, 271979242, 927004531, 927004523, 390735626]), 135, 128),
    "gaien": (([271979231, 271979245, 927004517, 927004525, 927004524], [934930031, 271979255, 927004521, 927004520, 927004515]), 68, 118),
    "tv": (([-898573319, -1328383043, -796894978],), 0, 82),
    "kan3n": (([116427350], [151697304]), 0, 88),
    "keyaki": (([-92702349, -137663255, 40969769],), 0, 0),
    "sakura": (([92702351],), 0, 56),
    "kan3": (([172247104, 172247700, 257224641], [-257224641, -172247700, 172247699, 257224639]), 252, 68),
    "imoarai": (([-257224643],), 0, 0),
    "udon": (([40969771],), 0, 0),
    "upper": (([(927004527, 0, 3)],), 0, 0),
    "back": (([(92688634, 0, 11), -40969770],), 0, 0),
    "foot": (([(927004527, 2, 7)],), 0, 0)}
NODES = {"X": ("roppongi", "gaien", "upper"), "B": ("roppongi", "back"), "R": ("roppongi", "tv", "kan3n"), "T": ("tv", "keyaki"),
         "S": ("keyaki", "sakura"), "K": ("keyaki", "kan3", "imoarai"), "Y": ("imoarai", "udon", "foot"), "U": ("udon", "gaien"),
         "V": ("upper", "back", "foot")}
LIGHTS = {"X", "R", "T", "S", "K"}
WIDTH = {"tv": 9.6, "keyaki": 12.0, "sakura": 8.0}      # m: the streets without a surface in the 3D city model, and the width taken there
WALK = {"tv": 3.2, "keyaki": 5.6, "sakura": 2.6}      # and that of their sidewalks
STEEP = {"kan3n": 0.04}
# the ring road runs through a tunnel under ヒルズ here; the model draws its road all the same, nine metres too high
TUNNEL = [(-112, 58.8), (-180, 16.4), (-176, -10), (-60, -74), (-34, -74), (-34, 2), (-60, 10), (-95, 30)]


def read_roads(path):
    return G.read_roads(path)         # (named here, so that the worker processes have this file's BOX and ORIGIN)


def read_buildings(path):
    return G.read_buildings(path)


# ---------------------------------------------------------------------- the heights
def fetch_tile(x, y, cache):
    path = os.path.join(cache, "dem", f"dem5a_15_{x}_{y}.png")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(TILES.format(x, y), headers={"User-Agent": "map-import/1.0"}), timeout=60) as r:
            raw = r.read()
        with open(path, "wb") as f:
            f.write(raw)
    return cv2.imread(path)


class Heights:
    """The ground as the laser saw it, without the houses: metres above the sea at plan points."""

    def __init__(self, cache, sigma=1.7):
        v = np.concatenate([fetch_tile(x, TILE[1], cache) for x in TILE[0]], 1).astype(int)
        v = v[..., 2] * 65536 + v[..., 1] * 256 + v[..., 0]
        h = np.where(v < 2 ** 23, v * 0.01, np.where(v == 2 ** 23, np.nan, (v - 2 ** 24) * 0.01))
        ok = np.isfinite(h).astype(np.float32)      # smoothed over about 7 m, and over the few points without a value
        blur = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)  # noqa: E731
        self.h = blur(np.nan_to_num(h)) / np.maximum(blur(ok), 1e-3)
        n = 2 ** 15
        lat, lon = G.ORIGIN
        px = lambda la, lo: (((lo + 180) / 360 * n - TILE[0][0]) * 256, ((1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n - TILE[1]) * 256)  # noqa: E731
        (u, v0), (x, y) = px(lat, lon), G.xy(lat + 0.001, lon + 0.001)
        u1, v1 = px(lat + 0.001, lon + 0.001)
        self.u, self.v, self.kx, self.ky = u, v0, (u1 - u) / x, (v1 - v0) / y

    def at(self, x, y):
        u, v = np.asarray(x, np.float32) * self.kx + self.u - 0.5, np.asarray(y, np.float32) * self.ky + self.v - 0.5
        s = u.shape
        return cv2.remap(self.h, u.reshape(1, -1).astype(np.float32) if u.ndim < 2 else u.astype(np.float32), v.reshape(1, -1).astype(np.float32) if v.ndim < 2 else v.astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(s).astype(float)


def near(line, X, Y, reach):
    """(distance to a polyline, metres along it) at the points of a grid that are nearer than reach; inf elsewhere."""
    P, S = line.p, line.s
    D, T = np.full(X.shape, np.inf), np.zeros(X.shape)
    for a, b, s in zip(P, P[1:], S):
        d = b - a
        L2 = float(d @ d)
        if L2 < 1e-9:
            continue
        m = (X > min(a[0], b[0]) - reach) & (X < max(a[0], b[0]) + reach) & (Y > min(a[1], b[1]) - reach) & (Y < max(a[1], b[1]) + reach)
        t = np.clip(((X[m] - a[0]) * d[0] + (Y[m] - a[1]) * d[1]) / L2, 0, 1)
        q = np.hypot(X[m] - a[0] - d[0] * t, Y[m] - a[1] - d[1] * t)
        i = np.flatnonzero(m)
        k = q < D.flat[i]
        D.flat[i[k]], T.flat[i[k]] = q[k], s + math.sqrt(L2) * t[k]
    return D, T


def ground(high, nodes, blocks, walk_of):
    """The ground on a grid of 4 m: along the streets their own height, smoothed over some 25 m and level across, beyond the
    sidewalks the lie of the land. {x0, y0, step, w, h, low, z}: z is base64 of int16, mm above low, row by row from the south."""
    step, x0, y0 = 4.0, BOX[0] - 32, BOX[1] - 32
    w, h = int((BOX[2] + 72 - x0) / step) + 1, int((BOX[3] + 72 - y0) / step) + 1
    X, Y = np.meshgrid(x0 + np.arange(w) * step, y0 + np.arange(h) * step)
    base = high.at(X, Y)
    k = np.hanning(33)
    k /= k.sum()
    level = {n: float(np.mean(high.at(p[0] + np.array([0, 5, -5, 0, 0]), p[1] + np.array([0, 0, 0, 5, -5])))) for n, p in nodes.items()}
    top, sum_w = np.zeros(X.shape), np.zeros(X.shape)
    free = np.zeros(X.shape)
    for b in blocks:
        line = Line(b["pts"])
        s = np.arange(0, line.L + 0.5, 1.0)
        z = high.at(*line.at(s).T)
        z = np.convolve(np.pad(z, 16, mode="reflect", reflect_type="odd"), k, "valid")
        if b["street"] in STEEP:      # (a ramp beside the tunnel, made gentler)
            for i in range(1, len(z)):
                z[i] = np.clip(z[i], z[i - 1] - STEEP[b["street"]], z[i - 1] + STEEP[b["street"]])
        for n, e in ((b["a"], s), (b["b"], line.L - s)):      # where streets meet they have one height
            z += (level[n] - z[0 if n == b["a"] else -1]) * np.clip(1 - e / min(32, line.L / 2), 0, 1) ** 2 * (3 - 2 * np.clip(1 - e / min(32, line.L / 2), 0, 1))
        b["z"] = z
        half = b["w"] / 2 + walk_of(b)
        D, T = near(line, X, Y, half + 16)
        on = np.isfinite(D)
        u = np.clip((half + 14 - D[on]) / 14, 0, 1)
        u = u * u * (3 - 2 * u)
        q = u ** 2 / (np.maximum(D[on] - b["w"] / 2, 0) + 1.5) ** 2      # the nearer street counts more
        top[on] += q * np.interp(T[on], s, z)
        sum_w[on] += q
        free[on] = np.maximum(free[on], u)
    out = np.where(sum_w > 0, free * top / np.maximum(sum_w, 1e-12) + (1 - free) * base, base)
    low = math.floor(out.min()) - 1
    v = np.round((out - low) * 1000).astype("<i2")
    return {"x0": x0, "y0": y0, "step": step, "w": w, "h": h, "low": low, "z": base64.b64encode(v.tobytes()).decode()}, out


def yonder(high, low):
    """The land round about on a grid of 20 m, for what stands far off."""
    step, x0, y0, n = 20.0, -900.0, -900.0, 91
    X, Y = np.meshgrid(x0 + np.arange(n) * step, y0 + np.arange(n) * step)
    v = np.round((cv2.GaussianBlur(high.at(X, Y), (0, 0), 1.0) - low) * 100).astype("<i2")
    return {"x0": x0, "y0": y0, "step": step, "w": n, "h": n, "low": low, "unit": 0.01, "z": base64.b64encode(v.tobytes()).decode()}


# ---------------------------------------------------------------------- the streets
def points(by, ways):
    n = []
    for w in ways:
        if w == 0:
            continue
        q = by[w[0]]["nodes"][w[1]:w[2]] if isinstance(w, tuple) else by[abs(w)]["nodes"][::-1 if w < 0 else 1]
        n += q[1:] if n and q[0] == n[-1] else q
    return np.array([G.xy(by[i]["lat"], by[i]["lon"]) for i in n], float)


def lines_of(osm, streets=STREETS, width=WIDTH):
    by = {e["id"]: e for e in osm["elements"]}
    out = {}
    for k, (parts, before, after) in streets.items():
        p = [points(by, w) for w in parts]
        q = p[0]
        if len(p) == 2:               # half way between the two carriageways
            a, b = Line(p[0]), Line(p[1])
            Q, T = a.at(np.arange(0, a.L, 4.0)), b.at(np.arange(0, b.L, 0.5))
            j = ((Q[:, None] - T[None]) ** 2).sum(2).argmin(1)
            ok = np.hypot(*(Q - T[j]).T) < 40
            q = ((Q + T[j]) / 2)[ok]
            h = np.hanning(9)
            q = np.stack([np.convolve(np.pad(q[:, i], 4, mode="reflect", reflect_type="odd"), h / h.sum(), "valid") for i in (0, 1)], 1)
        elif k in width:              # the map's corners, rounded
            l = Line(q)
            q = l.at(np.arange(0, l.L, 1.0))
            h = np.hanning(23)
            q = np.stack([np.convolve(np.pad(q[:, i], 11, mode="reflect", reflect_type="odd"), h / h.sum(), "valid") for i in (0, 1)], 1)
        out[k] = Line(q)
    if "kan3n" not in out:
        return out
    # the ring road's side of the crossing at 六丁目 begins in the middle of it
    r = out["roppongi"]
    c = r.at(np.arange(0, r.L, 0.5))
    q = out["kan3n"].p
    i = int(np.hypot(*(c - np.array([-184.0, 28.0])).T).argmin())
    out["kan3n"] = Line(np.vstack([c[i][None], q[np.hypot(*(q - c[i]).T) > 40]]))
    return out


def network(osm, road, streets=STREETS, meet=NODES, width=WIDTH):
    """Junction centres, and the blocks of the streets between them (a -> b in the direction the street is listed)."""
    line = lines_of(osm, streets, width)
    on = {k: [] for k in streets}
    for n, ks in meet.items():       # where the first two meet, or come nearest to each other; the rest at their nearest point
        a, b = line[ks[0]], line[ks[1]]
        A, B = a.at(np.arange(0, a.L, 0.5)), b.at(np.arange(0, b.L, 0.5))
        D = np.hypot(*(A[:, None] - B[None]).transpose(2, 0, 1))
        i, j = np.unravel_index(D.argmin(), D.shape)
        c = (A[i] + B[j]) / 2
        on[ks[0]].append((i * 0.5, n))
        on[ks[1]].append((j * 0.5, n))
        for k in ks[2:]:
            C = line[k].at(np.arange(0, line[k].L, 0.5))
            on[k].append((np.hypot(*(C - c).T).argmin() * 0.5, n))
    blocks, foot = [], {}
    for k, (_, before, after) in streets.items():
        ends = sorted(on[k])
        if before:
            ends = [(max(0, ends[0][0] - before), (k, "from")), *ends]
        if after:
            ends = [*ends, (min(ends[-1][0] + after, line[k].L), (k, "to"))]
        for (s0, a), (s1, b) in zip(ends, ends[1:]):
            p = line[k].at(np.arange(s0, s1 + 0.01, 1.0))
            c = v = None
            u = (p[-1] - p[0]) / math.dist(p[0], p[-1])
            if k in width:
                w = width[k]
            elif np.abs((p - p[0]) @ np.array([-u[1], u[0]])).max() < 2.5 and s1 - s0 > 40:
                c, v, w = G.middle(road, p[0], p[-1])
            else:
                p, w = middle(road, line[k], s0, s1, 24.0)
            blocks.append({"street": k, "a": a, "b": b, "p": p, "c": c, "v": v, "w": w})
            for i, n in ((0, a), (-1, b)):
                if c is not None:
                    foot.setdefault(n, []).append((c, v, 1.0))
                    continue
                j, m = min(16, len(p) // 3), min(34, len(p) // 2)
                q = p[m] - p[j] if i == 0 else p[-1 - j] - p[-1 - m]
                foot.setdefault(n, []).append((p[j if i == 0 else -1 - j], q / math.hypot(*q), 0.6))
    nodes = {}
    for i, f in foot.items():         # the point nearest to the middle lines that meet there
        mine = [(b, 0 if b["a"] == i else -1) for b in blocks if i in (b["a"], b["b"])]
        here = np.mean([b["p"][e] for b, e in mine], 0)
        if len(f) == 1:
            b, e = mine[0]
            nodes[i] = here if b["c"] is None else b["c"] + b["v"] * (b["v"] @ (here - b["c"]))
            continue
        A, y = np.eye(2) * 0.03, 0.03 * here
        for c, v, g in f:
            q = (np.eye(2) - np.outer(v, v)) * g
            A, y = A + q, y + q @ c
        nodes[i] = np.linalg.solve(A, y)
    for b in blocks:
        n0, n1 = nodes[b["a"]], nodes[b["b"]]
        if b["c"] is not None:        # on the middle line, but for the last metres inside the junctions
            on2 = [b["c"] + b["v"] * (b["v"] @ (n + d - b["c"])) for n, d in ((n0, b["v"] * 14), (n1, -b["v"] * 14))]
            b["pts"] = np.array([n0, *on2, n1])
        else:                         # the line bends into the junction
            p, L = b["p"], len(b["p"])
            for i, q in ((b["a"], p[0].copy()), (b["b"], p[-1].copy())):
                m = min(24, L // 2)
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
    def two(lanes, lane, median, walk, v, center="none"):
        side = max(0.25, w / 2 - lanes * lane - median / 2)
        return RoadSpec("main", lane, side, walk, v * KMH, center, "lane" if side > 0.9 else "none", lanes=lanes, median=median)
    return {"roppongi": lambda: two(3, 3.2, 4.4, 3.5, 50) if w > 24 else two(2, 3.1, 2.0, 3.5, 50), "gaien": lambda: two(2, 3.1, 1.2, 3.5, 40), "tv": lambda: two(1, 3.1, 0.0, 3.2, 40, "yellow"),
            "kan3n": lambda: two(2, 3.1, 1.5, 3.0, 40), "kan3": lambda: two(2, 3.1, 1.5, 3.0, 40), "keyaki": lambda: two(1, 3.2, 1.2, 4.0, 40),
            "sakura": lambda: two(1, 3.0, 0.0, 2.0, 30, "dashed"), "imoarai": lambda: two(1, 3.0, 0.0, 1.5, 30, "dashed"),
            "udon": lambda: RoadSpec("residential", 2.9, max(0.2, w / 2 - 2.9), 0.0, 20 * KMH, "none", "none"),
            "back": lambda: RoadSpec("residential", 2.75, max(0.15, w / 2 - 2.75), 0.0, 20 * KMH, "none", "none"),
            "upper": lambda: RoadSpec("residential", 3.2, max(0.2, w / 2 - 1.6), 1.0, 30 * KMH, "none", "none", oneway=True),
            "foot": lambda: RoadSpec("residential", 3.2, max(0.2, w / 2 - 1.6), 0.0, 20 * KMH, "none", "none", oneway=True)}[k]()


class Slopes(Town):
    @staticmethod
    def _size_junction(J, wo, specs=None):
        """The streets meet here at sharp angles, and some junctions lie close together: no larger than what is there."""
        Town._size_junction(J, wo, specs)
        J.radius = min(J.radius, V.RADIUS.get(getattr(J, "id", None), 24.0))

    def _make_pockets(self):
        """The strips in the middle of these streets are raised: no right-turn lanes in them."""


def trim_lines(data, keep=False):
    """The lines along the lanes end at the stop line, not on the zebra behind it. keep: what is a stop line
    for one street stays, and so do the lines across the junction; without it a stop line that lies askew to another street is cut
    away, and all the lines of a short block with it."""
    arms = []
    for J in data["junctions"]:
        if J["signalized"]:
            for R in data["roads"]:
                for i, end in ((0, R["a"]), (-1, R["b"])):
                    if end == J["id"]:
                        p = np.array(R["center"][i], float)
                        u = p - np.array(R["center"][1 if i == 0 else -2], float)
                        arms.append((p, u / np.hypot(*u), R["half_width"] + 1.0))
    back = data["cfg"].get("stop_line_setback", 5.0)
    out = []
    for q in data["markings"]:
        Q = np.array(q, float)
        if keep and any(np.ptp((Q - p) @ u) < 1.2 and np.ptp((Q - p) @ np.array([-u[1], u[0]])) > 1.8 and abs((Q - p).mean(0) @ u + back) < 1.5
                        and abs((Q - p).mean(0) @ np.array([-u[1], u[0]])) < w for p, u, w in arms):
            out.append(Q.round(2).tolist())
            continue
        for p, u, w in arms:
            a, b = (Q - p) @ u, (Q - p) @ np.array([-u[1], u[0]])
            here = (np.abs(a) < back + 25) & (a < (8 if keep else 1e9)) & (np.abs(b) < w)
            if not here.any() or a[here].max() < 0.05 - back or np.ptp(b[here]) > 1.2 and np.ptp(a[here]) < 1.2:
                continue                      # not here, ends before it, or lies across the road (the stop line itself)
            cut, n = [], len(Q)
            for i in range(n):
                e, f = a[i] + back, a[(i + 1) % n] + back
                if e <= 0:
                    cut.append(Q[i])
                if (e <= 0) != (f <= 0):
                    cut.append(Q[i] + (Q[(i + 1) % n] - Q[i]) * e / (e - f))
            Q = np.array(cut)
            if len(Q) < 3:
                break
        if len(Q) >= 3:
            out.append(Q.round(2).tolist())
    data["markings"] = out


def zebras(blocks, V=V):
    """(block, metres along it) of the zebras of the survey."""
    out = []
    for k, s in V.ZEBRAS:
        for i, b in enumerate(blocks):
            if b["street"] == k:
                L = arc(b["pts"])[-1]
                if s < L:
                    out.append((i, s))
                    break
                s -= L
    return out


def town_of(nodes, blocks):
    cfg = town_config()
    index = {n: i for i, n in enumerate(nodes)}
    V.RADIUS = {index[n]: r for n, r in V.RADII.items()}
    roads = [(index[b["a"]], index[b["b"]], b["pts"], spec(b["street"], b["w"])) for b in blocks]
    t = Slopes.from_graph(SEED, cfg, [nodes[n] for n in nodes], roads, {index[n] for n in LIGHTS}, [], name=f"roppongi_{VERSION}", zebras=zebras(blocks))
    t.max_vehicle_dims, t.extra_lots, t.trees = (6.0, 2.0), False, []
    for J in t.junctions:             # wide streets: green for as long as it takes to walk over them
        if J.signalized:
            J.green = max(J.green, min(27.0, 5.0 + 2 * max(roads[q["road"]][3].half_width for q in J.arms) / 1.35))
    return t


# ---------------------------------------------------------------------- the ground
def polygon(p):
    m = G.Mask()
    m.fill(np.asarray(p, float))
    return m.a


def surfaces(cache):
    paths = [G.fetch(f"{k}/{m}_{k}", cache) for k in ("bldg", "tran") for m in SHEETS]
    n = len(SHEETS)
    with cf.ProcessPoolExecutor(4) as ex:
        a, b = ex.map(read_buildings, paths[:n]), ex.map(read_roads, paths[n:])
        found, areas = [f for r in a for f in r], [f for r in b for f in r]
    road, walk, isle = G.Mask(), G.Mask(), G.Mask()
    for code, q in areas:
        {"1000": road, "1020": road, "3000": isle}.get(code, walk).fill(q)
    tunnel = polygon(TUNNEL)
    for m in (road, walk, isle):
        m.a &= 1 - tunnel
    road.a = cv2.morphologyEx(road.a | isle.a, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return found, road, walk, isle


def draw_missing(road, walk, nodes, blocks):
    """The streets that the 3D city model lacks, along the lines of the map, with round corners and sidewalks."""
    m, w = G.Mask(), G.Mask()
    for b in blocks:
        if b["street"] in WIDTH:
            p = b["p"]
            if b["b"] == (b["street"], "to"):      # on beyond the edge of the box
                p = np.concatenate([p, p[-1] + (p[-1] - p[-9]) / math.dist(p[-1], p[-9]) * np.arange(1, 60)[:, None]])
            strip(m, p, b["w"])
            strip(w, p, b["w"] + 2 * WALK[b["street"]])
    road.a |= m.a
    for n, r in (("R", 6.0), ("T", 7.0), ("S", 7.0), ("K", 6.0)):
        x, y = int((nodes[n][0] - m.x0) / RES), int((m.y1 - nodes[n][1]) / RES)
        box = (slice(max(0, y - 260), y + 260), slice(max(0, x - 260), x + 260))
        c = cv2.morphologyEx(np.pad(road.a[box], 120), cv2.MORPH_CLOSE, disc(r))[120:-120, 120:-120]
        road.a[box] |= c
    walk.a |= w.a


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
        p = G.simple(b["ring"], 1.5) if h > (7 if x0 - 110 < x < x1 + 110 and y0 - 110 < y < y1 + 110 else 16 if x0 - 200 < x < x1 + 200 and y0 - 200 < y < y1 + 200 else 28) else None
        if p is not None and not (x0 - 5 < x < x1 + 5 and y0 - 5 < y < y1 + 5):
            out.append({"p": r2(p), "h": round(h, 1), "floors": b["floors"]})
    return out


def towers(cache, high, low):
    """High houses beyond the plan, standing on the ground there."""
    with cf.ProcessPoolExecutor(2) as ex:
        out = [t for r in ex.map(read_towers, [G.fetch(f"bldg/{m}_bldg", cache) for m in SHEETS]) for t in r]
    for t in out:
        c = np.mean(t["p"], 0)
        t["z0"] = round(float(high.at(c[0], c[1])) - low, 1)
    return out


# ---------------------------------------------------------------------- the survey on the plan
def ways(blocks):
    out = {}
    for b in blocks:
        out.setdefault(b["street"], []).extend(b["pts"].tolist() if b["street"] not in out else b["pts"].tolist()[1:])
    return {k: Line(p) for k, p in out.items()}


def frontage(line, ring, side, reach):
    """Which stretch of a street a house takes up on one side: (from, to, how far its wall is from the middle), or None."""
    S = np.arange(0.0, line.L, 0.5)
    P, U = line.at(S), line.u(S)
    if np.hypot(*(ring[:, None] - P[None, ::6]).transpose(2, 0, 1)).min() > reach + 60:
        return None
    q = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(math.dist(a, b) / 0.5)))[:, None] for a, b in zip(ring, np.roll(ring, -1, 0))])
    D = q[:, None] - P[None]
    j = np.argmin((D ** 2).sum(2), 1)
    d = side * (U[j, 0] * D[np.arange(len(q)), j, 1] - U[j, 1] * D[np.arange(len(q)), j, 0])
    ok = (d > 0) & (d < reach) & (j > 0) & (j < len(S) - 1)
    if ok.sum() < 3:
        return None
    m = d[ok].min()
    s = S[j[ok & (d < m + 1.5)]]
    return float(s.min()), float(s.max()), float(m)


REACH = {"roppongi": 36.0, "gaien": 27.0, "keyaki": 30.0, "kan3": 24.0, "back": 14.0, "imoarai": 15.0, "udon": 12.0}


def looks(blds, way, V=V, far=REACH):
    """{number of the house: what the survey says of it}, with the pieces of the ground floor as points of the plan."""
    out, reach = {}, {}
    for k, e, s, look in V.HOUSES:
        side = 1 if e == "L" else -1
        if (k, side) not in reach:
            reach[k, side] = [(i, f) for i, b in enumerate(blds) if (f := frontage(way[k], b["p"], side, far[k]))]
        near_ = [(max(f[0] - s, s - f[1], 0) * 2 + f[2], i, f) for i, f in reach[k, side] if f[0] - 3 < s < f[1] + 3]
        if not near_:
            print("no house at", k, e, s)
            continue
        _, i, (a, b, d) = min(near_)
        q = {x: y for x, y in look.items() if x != "ground"}
        if "ground" in look:
            at = lambda t: r2(way[k].at(t) + np.array([-1, 1]) * way[k].u(t)[::-1] * side * d)  # noqa: B023, E731
            q["ground"] = [[*at(a + (b - a) * u if side > 0 else b - (b - a) * u), *at(a + (b - a) * v if side > 0 else b - (b - a) * v), w] for u, v, w in look["ground"]]
        if i in out and "ground" in out[i] and "ground" in q:      # a corner house that two streets tell of
            out[i]["ground"] += q["ground"]
        elif i not in out:
            out[i] = q
    return out


def things(road, way, V=V):
    """What the survey saw along the streets; single things never stand on a carriageway: they go outwards to the sidewalk."""
    out = []
    for k, st, s, d, *v in V.THINGS:
        w = way[st]
        if k not in ("hoarding", "bikes", "planter", "rail", "wall", "hedge", "fence"):
            r, u = (1.3 if k == "truck" else 0.45), w.u(s)
            on = lambda d: any(road.at(*(w.at(s) + np.array([-1, 1]) * u[::-1] * (d + q) + u * t)) for q in (-r, 0, r) for t in (-r, 0, r))  # noqa: B023, E731
            d = next((e for e in (d + math.copysign(0.25 * i, d) for i in range(28)) if not on(e)), None)
            if d is None:
                print("no room for", k, st, s)
                continue
        at = lambda t, o=0.0: r2(w.at(t) + np.array([-1, 1]) * w.u(t)[::-1] * (d + math.copysign(o, d)))  # noqa: B023, E731
        u = w.u(s)
        o = {"k": k, "th": round(math.atan2(u[1], u[0]), 3), "s": 1 if d >= 0 else -1, "st": st}
        if k in ("hoarding", "bikes", "planter", "rail", "wall", "hedge", "fence"):
            e = v.pop(0)
            n = max(1, round((e - s) / 3))
            r, best = (0.1 if k in ("rail", "fence") else 0.3), (0, 0, 0)
            for o_ in (0, 0.15, 0.3, 0.45, 0.6):
                Q = [at(s + (e - s) * i / n, o_) for i in range(n + 1)]
                off = [not any(road.at(x + a, y + c) for a in (-r, 0, r) for c in (-r, 0, r)) for x, y in Q]
                i = 0
                while i <= n:             # the longest stretch beside the carriageway
                    j = i
                    while j <= n and off[j]:
                        j += 1
                    if j - i > best[0]:
                        best, P = (j - i, i, o_), Q
                    i = max(j, i + 1)
            m, i, _ = best
            if m < 2:
                print("no room for", k, st, s)
                continue
            if m <= n:
                print("shorter:", k, st, s, f"{m} of {n + 1} points")
            o["p"] = P[i:i + m]
        else:
            o["x"], o["y"] = at(s)
        out.append({**o, "v": v})
    return out


def rows(road, way, nodes, blds, V=V, room=lambda n, kind: 0 if n in "VYU" else 21 if kind == "rail" else 23):
    """Trees, rails, lamps and the like in rows along the kerbs; none on the junctions (room: how far off), on a carriageway or in
    a house."""
    solid = G.Mask()
    for b in blds:
        solid.fill(np.asarray(b["p"], float))
    out = {"trees": [], "things": [], "rails": []}
    free = lambda x, y, r: not any(road.at(x + a * r, y + c * r) or solid.at(x + a * r, y + c * r) for a, c in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)))  # noqa: E731
    clear = lambda x, y, kind: all(math.dist((x, y), c) > room(n, kind) for n, c in nodes.items() if isinstance(n, str))  # noqa: E731
    for kind, k, side, s0, s1, step, d, *v in V.ROWS:
        last = None
        for s in np.arange(s0, min(way[k].L, s1) - 0.5, step):
            q = along(road, way, k, side, s, d)
            if q is None or not free(q[0], q[1], 0.3) or not clear(q[0], q[1], kind):
                last = None
                continue
            if kind == "rail":        # from post to post
                if last is not None and 1.5 < math.dist(last, q[:2]) < step * 1.6:
                    out["rails"].append([*r2(last), *r2(q[:2]), side, k])
                last = q[:2]
            elif kind in ("ginkgo", "bare", "zelkova", "ever"):
                out["trees"].append([round(q[0], 2), round(q[1], 2), kind, *v])
            else:
                out["things"].append({"k": kind, "st": k, "x": round(q[0], 2), "y": round(q[1], 2), "th": round(q[2] + (0 if side > 0 else math.pi), 3), "v": v})
    return out


def viaduct(osm, way):
    """The line of the expressway over 六本木通り: the middle between its two carriageways, as [x, y] every 6 m."""
    by = {e["id"]: e for e in osm["elements"]}
    w = way["roppongi"]
    P = []
    for e in osm["elements"]:
        if e["type"] == "way" and e.get("tags", {}).get("highway") == "motorway":
            l = Line(np.array([G.xy(by[i]["lat"], by[i]["lon"]) for i in e["nodes"]], float))
            P.append(l.at(np.arange(0, l.L, 1.0)))
    P = np.concatenate(P)
    S = np.arange(0, w.L, 6.0)
    d = []
    for s in S:
        p, u = w.at(s), w.u(s)
        q = P - p
        a, b = q @ u, q @ np.array([-u[1], u[0]])
        near_ = b[(np.abs(a) < 4) & (np.abs(b) < 25)]
        d.append((near_.min() + near_.max()) / 2 if len(near_) else np.nan)
    d = np.array(d)
    ok = np.isfinite(d)
    d = np.interp(S, S[ok], d[ok])
    k = np.hanning(15)
    d = np.convolve(np.pad(d, 7, mode="edge"), k / k.sum(), "valid")
    return [r2(w.at(s) + np.array([-1, 1]) * w.u(s)[::-1] * e) for s, e in zip(S, d)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "plateau"))
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "towns"))
    a = ap.parse_args()
    found, road, walk, isle = surfaces(a.cache)
    with open(os.path.join(ROOT, "data", "osm", "osm_roppongi.json")) as f:
        osm = json.load(f)
    nodes, blocks = network(osm, road)
    draw_missing(road, walk, nodes, blocks)
    for b in blocks:                  # hairline gaps between the sheets, and crossings laid like a sidewalk, are road
        strip(road, b["p"], b["w"] - 0.8)
    high = Heights(a.cache)
    land, _ = ground(high, nodes, blocks, lambda b: WALK.get(b["street"], 3.0 if b["w"] > 9 else 1.0))
    keep = road.a.copy()
    found = G.clear(found, road, blocks)
    road.a = keep
    town = town_of(nodes, blocks)
    hatch(town, blocks, "keyaki", 0.55)
    arrows(town)
    crossings(town, isle)
    isle.a &= road.a
    road.a &= 1 - isle.a
    walk.a = cv2.morphologyEx(road.a | walk.a | isle.a, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & (1 - road.a)
    way = ways(blocks)
    laid = {}
    for name, parts in (("setts", V.SETTS), ("red", V.RED)):
        m = G.Mask()
        for k, s0, s1 in parts:
            strip(m, way[k].at(np.arange(s0, min(s1, way[k].L), 1.0)), 24 if k == "keyaki" else 9)
        laid[name] = m.a & road.a
    data = export_town(town)
    trim_lines(data)
    R, pad = Raster(BOX, RES), int(20 / RES)
    cut = lambda m: m[pad:pad + R.H, pad:pad + R.W]  # noqa: E731
    data["surfaces"] = {"road": trace_shapes(cut(road.a), R, 4.0), "sidewalk": trace_shapes(cut(walk.a), R, 2.0)}
    data["bbox"], data["origin"], data["far_town"] = list(BOX), [0.0, 0.0], False
    data["terrain"] = land
    data["source"] = {"osm": "data/osm/osm_roppongi.json", "plateau": "13103 港区 2025", "heights": "国土地理院 標高タイル DEM5A", "survey": "scripts/roppongi_survey.py"}
    data["attribution"] = "© OpenStreetMap contributors (ODbL) / 国土交通省 PLATEAU・国土地理院 標高タイル を加工して作成"
    data["streets"] = {k: [i for i, b in enumerate(blocks) if b["street"] == k] for k in STREETS}
    data["nodes"] = {n: i for i, n in enumerate(nodes) if isinstance(n, str)}
    blds = G.buildings(found, road, walk)
    z0 = [round(b["z0"] - land["low"], 2) for b in found if (p := G.simple(b["ring"], 0.22)) is not None and b["h"] >= 2.2 and abs(cv2.contourArea(p)) >= 6]
    assert len(z0) == len(blds)
    k, e, s = V.DRUM
    drum = min((i for i, b in enumerate(blds) if (f := frontage(way[k], b["p"], 1, 40.0)) and f[0] - 3 < s < f[1] + 3), key=lambda i: abs(blds[i]["h"] - 21))
    look = looks(blds, way)
    look[drum] = {"drum": 1}
    k, s0, s1, d0, d1 = V.TENT
    at = lambda s, d: way[k].at(s) + np.array([-1, 1]) * way[k].u(s)[::-1] * d  # noqa: E731
    solid = G.Mask()
    for b in blds:
        solid.fill(b["p"])
    x0, y0, x1, y1 = BOX
    trees = [G.xy(e["lat"], e["lon"]) for e in osm["elements"] if e["type"] == "node" and e.get("tags", {}).get("natural") == "tree"]
    trees = [[*r2(t), *V.tree(*t)] for t in trees if x0 < t[0] < x1 and y0 < t[1] < y1]
    rng = np.random.default_rng(SEED)
    for q in V.GROVES:
        m, p = polygon(q) & (1 - (road.a | walk.a | solid.a)), np.array(q, float)
        for x in np.arange(p[:, 0].min(), p[:, 0].max(), 6.5):
            for y in np.arange(p[:, 1].min(), p[:, 1].max(), 6.5):
                c = (x + rng.uniform(-2, 2), y + rng.uniform(-2, 2))
                i, j = int((c[0] - solid.x0) / RES), int((solid.y1 - c[1]) / RES)
                if m[j - 6:j + 7, i - 6:i + 7].all():
                    trees.append([*r2(c), "bare" if rng.random() < 0.3 else "ever", round(rng.uniform(6, 9.5), 1)])
    plaza = polygon(TUNNEL) & (1 - (road.a | walk.a))
    data["roppongi"] = {
        "looks": look, "z0": z0, "things": things(road, way), "rows": rows(road, way, nodes, blds), "trees": trees, "towers": towers(a.cache, high, land["low"]),
        "isles": trace_shapes(cut(isle.a), R, 2.0), "viaduct": viaduct(osm, way), "tent": [r2(at(s, d)) for s, d in ((s0, d0), (s1, d0), (s1, d1), (s0, d1))],
        "drum": drum, "bridge": [*r2(way[V.BRIDGE[0]].at(V.BRIDGE[1])), round(float(math.atan2(*way[V.BRIDGE[0]].u(V.BRIDGE[1])[::-1])), 4)], "setts": trace_shapes(cut(laid["setts"]), R, 2.0), "red": trace_shapes(cut(laid["red"]), R, 1.0), "plaza": trace_shapes(cut(plaza), R, 3.0),
        "groves": [r2(q) for q in V.GROVES], "far": yonder(high, land["low"]), "ways": {k: r2(w.at(np.arange(0, w.L, 2.0))) for k, w in way.items()}}
    minor = {l["id"]: V.WAIT[k] for k in V.WAIT for l in data["lane_graph"]["lanes"] if l["road"] in data["streets"][k]}
    for c in data["lane_graph"]["conns"]:     # the narrow corners: who gives way there waits before the bend, not in it
        if c["from"] in minor and c.get("wait"):
            c["wait"] = min(c["wait"], minor[c["from"]])
    raw = G.pack(blds)
    path = os.path.join(a.out, f"town_roppongi_{VERSION}.json")
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(a.out, f"roppongi_{VERSION}.bin"), "wb") as f:
        f.write(raw)
    s = {k: 0.0 for k in STREETS}
    for b in blocks:
        L, g = arc(b["pts"])[-1], np.gradient(b["z"])
        print(f"{b['street']:9} {str(b['a']):20} -> {str(b['b']):20} {L:6.1f} m, {b['w']:.1f} m wide, from s = {s[b['street']]:.0f}, {b['z'][0]:.1f} -> {b['z'][-1]:.1f} m, slope {100 * g.min():.1f} .. {100 * g.max():.1f} %")
        s[b["street"]] += L
    for n in NODES:
        print(n, r2(nodes[n]), f"r = {town.junctions[data['nodes'][n]].radius:.1f}", end="; ")
    print("\n", len(nodes), "junctions,", len(blocks), "blocks,", len(blds), "buildings,", len(look), "of them surveyed,", len(data["roppongi"]["towers"]), "far off,", len(raw), "+", os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
