#!/usr/bin/env python3
"""Iroha-zaka (いろは坂, Nikko): the real pair of one-way mountain roads as one ring for KeiSim Next (web/next, ?place=irohazaka).

    uv run scripts/export_irohazaka.py            # -> web/towns/town_irohazaka_v1.json and web/towns/irohazaka_v1.bin

Down the First (第一いろは坂, 28 bends) from 中宮祠 to 馬返し, up the Second (第二いろは坂, 20 bends) to 明智平, through the
明智 tunnels and along the lake back to the top: 15.8 km. The plan of the road is OpenStreetMap's
(data/osm/osm_irohazaka.json: the ways of DOWN and UP), its height and the land are the elevation tiles of the
Geospatial Information Authority of Japan (地理院タイル 標高タイル: DEM5A, laser survey, 5 m; DEM10B round it). The tiles are
fetched once into --cache (about 7.5 MB, not kept in git). Both are smoothed to what a car can drive on: the map's points
are a metre off here and there, and a 5 m grid knows the bench of the road only roughly. Under the bridges and over the
tunnels the survey is not the road's: there its height runs evenly from one end to the other.

Two places are not as they are: at 馬返し the two roads meet the highway from Nikko, here the ring turns round between them
(TURN_R); and at the junction by the lake the way simply turns right.

The JSON is a keisim-town with one closed road, the lanes of a lane_graph (one down, two up, one along the lake) and
"iroha": the road's height and half its width every 4 m, what lies where along it (parts, spans) and its 48 numbered
bends. The .bin is gzip: a JSON line about three nested height grids, then their int16 values (row by row from the
north-west, differences from the left neighbour).
Map data (c) OpenStreetMap contributors, ODbL 1.0. Elevation: 国土地理院 標高タイル（基盤地図情報数値標高モデル）を加工して作成.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import math
import os
import urllib.request

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
VERSION = "v1"
ORIGIN = (36.7412, 139.5145)          # latitude, longitude of the plan's (0, 0)
# the ways of the descent in order (the last ones cross the river at 馬返し), and of the ascent with the way back to its top
DOWN = [432840113, 48115251, 986511513, 986511514, 986511512, 426322458, 426322450, 425374175, 425374176, 1536802320,
        1536802319]
UP = [426182285, 426182284, 986511510, 986511511, 48049510, 1574985861, 1574985860, 890768957, 70168817, 415392666, 415392665,
      70168832, 70168828, 955617849, 421438440, 421438441, 431809455, 238689611]
KUROKAMI = 610867765                   # the car park of 黒髪平: between れ and そ
LAKE = 431809455                      # from this way on the road is one lane each way
TURN_R = 12.0                         # m: the turn between the two roads at the bottom (this one is not on the map)
KANA = "いろはにほへとちりぬるをわかよたれそつねならむうゐのおくやまけふこえてあさきゆめみしゑひもせすん"     # one letter a bend: the ascent has the first 20
R_MIN, R_LAKE = 6.6, 10.0             # m: the tightest bend of the centre line; the turn at the junction by the lake
LANE, SHOULDER = 4.0, 0.75            # m: down, a single wide lane between its edge lines
LANE2, SHOULDER2 = 3.25, 0.6          # m: up two lanes, along the lake one each way
WIDEN = 1.25                          # m more on either side in the tightest bends
SPEED = round(40 / 3.6, 4)
TILES = "https://cyberjapandata.gsi.go.jp/xyz/{kind}/{z}/{x}/{y}.png"
# kind, zoom, box (south, west, north, east)
SHEETS = {"near": ("dem5a_png", 15, (36.727, 139.493, 36.755, 139.536)),
          "mid": ("dem_png", 14, (36.715, 139.47, 36.775, 139.555)),
          "far": ("dem_png", 12, (36.62, 139.36, 36.88, 139.68))}
# the grids written: name -> (west, south, east, north, step [m], height step [m])
GRIDS = {"near": (-1650.0, -1700.0, 1850.0, 900.0, 5.0, 0.1), "mid": (-3400.0, -2600.0, 3000.0, 3600.0, 25.0, 0.25),
         "far": (-12500.0, -12000.0, 12500.0, 13500.0, 125.0, 0.5)}

_la = math.radians(ORIGIN[0])
KY = 111132.92 - 559.82 * math.cos(2 * _la) + 1.175 * math.cos(4 * _la)      # m per degree
KX = 111412.84 * math.cos(_la) - 93.5 * math.cos(3 * _la)


def tile_xy(lat, lon, z):
    n = 2 ** z
    return (lon + 180) / 360 * n, (1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * n


class Sheet:
    """A mosaic of elevation tiles, sampled at plan coordinates."""

    def __init__(self, kind, z, box, cache):
        s, w, n, e = box
        (x0, y1), (x1, y0) = tile_xy(s, w, z), tile_xy(n, e, z)
        self.x0, self.y0, self.z = int(x0), int(y0), z
        jobs = [(x, y) for x in range(int(x0), int(x1) + 1) for y in range(int(y0), int(y1) + 1)]
        with cf.ThreadPoolExecutor(6) as ex:
            tiles = list(ex.map(lambda j: self.tile(kind, z, *j, cache), jobs))
        self.h = np.full(((int(y1) - self.y0 + 1) * 256, (int(x1) - self.x0 + 1) * 256), np.nan, np.float32)
        for (x, y), t in zip(jobs, tiles):
            self.h[(y - self.y0) * 256:(y - self.y0 + 1) * 256, (x - self.x0) * 256:(x - self.x0 + 1) * 256] = t

    @staticmethod
    def tile(kind, z, x, y, cache):
        path = os.path.join(cache, f"{kind}_{z}_{x}_{y}.png")
        if not os.path.exists(path):
            os.makedirs(cache, exist_ok=True)
            req = urllib.request.Request(TILES.format(kind=kind, z=z, x=x, y=y), headers={"User-Agent": "elevation-import/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r, open(path, "wb") as f:
                f.write(r.read())
        a = cv2.imread(path, cv2.IMREAD_COLOR).astype(np.int64)
        v = a[..., 2] * 65536 + a[..., 1] * 256 + a[..., 0]
        return np.where(v == 2 ** 23, np.nan, np.where(v < 2 ** 23, v, v - 2 ** 24) * 0.01)

    def __call__(self, x, y):
        px, py = tile_xy(ORIGIN[0] + np.asarray(y) / KY, ORIGIN[1] + np.asarray(x) / KX, self.z)
        shape = np.shape(px)
        mx, my = (np.atleast_2d((p - o) * 256 - 0.5).astype(np.float32) for p, o in ((px, self.x0), (py, self.y0)))
        return cv2.remap(self.h, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(shape)


def whittaker(f, w, lam, order=3):
    """The smooth curve through the samples f (n, k) with weights w: least squares with a penalty on its order-th difference."""
    n = len(f)
    c = np.array([(-1) ** (order - i) * math.comb(order, i) for i in range(order + 1)], float)
    band = np.zeros((order + 1, n))                       # band[k][i] = A[i, i + k]
    band[0] = w
    for i in range(order + 1):
        for j in range(i, order + 1):
            band[j - i][i:n - order + i] += lam * c[i] * c[j]
    # banded LDL^T
    d, u = np.zeros(n), np.zeros((order + 1, n))
    for i in range(n):
        for k in range(order + 1):
            if i + k >= n:
                break
            v = band[k][i] - sum(d[i - m] * u[m][i - m] * u[m + k][i - m] for m in range(1, order + 1 - k) if i - m >= 0)
            if k == 0:
                d[i] = v
            else:
                u[k][i] = v / d[i]
    y = (np.asarray(f, float).reshape(n, -1) * np.asarray(w)[:, None]).copy()
    for i in range(n):
        for m in range(1, order + 1):
            if i - m >= 0:
                y[i] -= u[m][i - m] * y[i - m]
    y /= d[:, None]
    for i in range(n - 1, -1, -1):
        for m in range(1, order + 1):
            if i + m < n:
                y[i] -= u[m][i] * y[i + m]
    return y.reshape(np.shape(f))


def arc(p):
    return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])


def resample(p, ds):
    c = arc(p)
    s = np.linspace(0, c[-1], int(round(c[-1] / ds)) + 1)
    return np.column_stack([np.interp(s, c, p[:, 0]), np.interp(s, c, p[:, 1])])


def headings(p, ds=0.5):
    """Heading and curvature along the closed line p."""
    q = np.concatenate([p[-8:], p, p[:8]])
    th = np.unwrap(np.arctan2(np.gradient(q[:, 1]), np.gradient(q[:, 0])))
    return th[8:-8], (np.gradient(th) / ds)[8:-8]


def smooth_ring(f, w, lam, pad=400):
    q = whittaker(np.concatenate([f[-pad:], f, f[:pad]]), np.concatenate([w[-pad:], w, w[:pad]]), lam)
    return q[pad:-pad]


def even(p):
    """The closed line p at points half a metre apart, an even number of them (its length is whole metres)."""
    q = np.vstack([p, p[:1]])
    c = arc(q)
    s = np.arange(2 * int(round(c[-1]))) * c[-1] / (2 * int(round(c[-1])))
    return np.column_stack([np.interp(s, c, q[:, 0]), np.interp(s, c, q[:, 1])])


def turns(p, least):
    """Every turn of more than `least` degrees: (first, middle, last sample, degrees)."""
    th, k = headings(p)
    out, i = [], 0
    while i < len(p):
        if abs(k[i]) < 1 / 40:
            i += 1
            continue
        j = i
        while j < len(p) - 1 and abs(k[j]) >= 1 / 40 and k[j] * k[i] > 0:
            j += 1
        if abs(th[j] - th[i]) > math.radians(least):
            out.append((i, i + int(np.argmin(np.abs(th[i:j + 1] - (th[i] + th[j]) / 2))), j, math.degrees(th[j] - th[i])))
        i = j + 1
    return out


def road_line():
    """The ring's centre line every 0.5 m, from the map: line, the map's own points, and what is where (m along it)."""
    with open(os.path.join(ROOT, "data", "osm", "osm_irohazaka.json"), encoding="utf-8") as f:
        osm = json.load(f)["elements"]
    node = {e["id"]: ((e["lon"] - ORIGIN[1]) * KX, (e["lat"] - ORIGIN[0]) * KY) for e in osm if e["type"] == "node"}
    way = {e["id"]: e for e in osm if e["type"] == "way"}

    def chain(ws):
        ids = []
        for w in ws:
            assert not ids or ids[-1] == way[w]["nodes"][0], w
            ids += way[w]["nodes"][1:] if ids else way[w]["nodes"]
        return resample(np.array([node[i] for i in ids]), 0.5)
    down, up = chain(DOWN), chain(UP)
    # the junction by the lake is a corner on the map: a quarter of a circle between its two legs
    lake = np.array(node[way[LAKE]["nodes"][0]])
    m = int(np.hypot(*(up - lake).T).argmin())
    u, v = up[m - 60] - up[m], up[m + 60] - up[m]
    u, v = u / np.hypot(*u), v / np.hypot(*v)
    half = math.acos(float(u @ v)) / 2
    c, cut = up[m] + (u + v) / np.hypot(*(u + v)) * R_LAKE / math.sin(half), int(R_LAKE / math.tan(half) * 2)
    t0, t1 = (math.atan2(*(q - c)[::-1]) for q in (up[m - cut], up[m + cut]))
    t = np.linspace(t0, t0 - (t0 - t1) % (2 * math.pi), int(R_LAKE * (math.pi - 2 * half) * 2))[1:-1]
    c_lake = c - R_LAKE * (u + v) / np.hypot(*(u + v))
    up = np.vstack([up[:m - cut + 1], c + R_LAKE * np.column_stack([np.cos(t), np.sin(t)]), up[m + cut:]])
    # the turn at the bottom: the circle that touches both roads on their right, before the ascent's first bridge
    side = []
    for q in (down, up):
        t = np.gradient(whittaker(q, np.ones(len(q)), 3e4), axis=0)
        side.append(np.column_stack([t[:, 1], -t[:, 0]]) / np.hypot(*t.T)[:, None])
    a0, b1 = len(down) - 600, 300
    ca, cb = down[a0:] + side[0][a0:] * TURN_R, up[:b1] + side[1][:b1] * TURN_R
    miss = np.hypot(*(ca[:, None] - cb[None]).transpose(2, 0, 1))
    a, b = np.unravel_index(miss.argmin(), miss.shape)
    c, a = (ca[a] + cb[b]) / 2, a + a0
    t0, t1 = (math.atan2(*(q - c)[::-1]) for q in (down[a], up[b]))
    t = np.linspace(t0, t0 - (t0 - t1) % (2 * math.pi), int(TURN_R * ((t0 - t1) % (2 * math.pi)) / 0.5))[1:-1]
    raw = even(np.vstack([down[:a], c + TURN_R * np.column_stack([np.cos(t), np.sin(t)]), up[b:-1]]))
    p = even(smooth_ring(raw, np.ones(len(raw)), 3e4))
    # the map's bends are drawn tighter than a bus can turn: open them round their own centres, by a metre or two
    for _ in range(12):
        _, k = headings(p)
        move = np.zeros_like(p)
        for i, m, j, _deg in turns(p, 95):
            w = (j - i) // 4
            q = p[m - w:m + w + 1]                          # the middle half of the bend: its circle
            A = np.column_stack([2 * q, np.ones(len(q))])
            cx, cy, e = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]
            r = min(math.sqrt(e + cx * cx + cy * cy), 1 / float(np.quantile(np.abs(k[i:j + 1]), 0.9)))
            if r < R_MIN:
                t = np.arange(len(p))
                fall = np.clip(1 - np.maximum(0, np.maximum(i - t, t - j)) / 60.0, 0, 1)
                fall = fall * fall * (3 - 2 * fall)
                d = p - [cx, cy]
                d /= np.maximum(1.0, np.hypot(*d.T))[:, None]
                out = np.minimum(1.0, np.hypot(*(p - [cx, cy]).T) / r)[:, None]
                move += d * out * (fall * min(0.5, R_MIN * 1.02 - r))[:, None]
        if not move.any():
            break
        p = even(smooth_ring(p + move, np.ones(len(p)), 3e4))

    def at(n, lo=0, hi=None):
        d = np.hypot(*(p[lo:hi] - np.array(node[n] if np.isscalar(n) else n)).T)
        return (lo + int(d.argmin())) * 0.5
    half = len(down) - 400
    spans = []
    for w in DOWN[2:] + UP:
        t = way[w]["tags"]
        kind = "gallery" if t.get("tunnel") == "avalanche_protector" else "tunnel" if "tunnel" in t else "bridge" if "bridge" in t else None
        if kind:
            lim = (0, half + 400) if w in DOWN else (half, None)
            n = way[w]["nodes"]
            spans.append({"kind": kind, "s0": at(n[0], *lim), "s1": at(n[-1], *lim), "name": t.get(kind + ":name", "")})
    foot = at(down[a], half - 400, half + 400), at(up[b], half - 400, half + 400)      # where the turn at the bottom begins and ends
    return p, raw, spans, foot, at(c_lake, half), at(KUROKAMI, half)


def road_height(p, spans, near, mid):
    """The road's height every 0.5 m: a smooth line through the survey along it, straight through tunnels and over bridges."""
    th, _ = headings(p)
    raw = []
    for o in (-1.2, 0.0, 1.2):
        x, y = p[:, 0] - np.sin(th) * o, p[:, 1] + np.cos(th) * o
        h = near(x, y)
        raw.append(np.where(np.isfinite(h), h, mid(x, y)))
    raw = np.median(raw, axis=0)
    base, own = np.ones(len(p)), raw.copy()
    for q in spans:
        far = 24 if q["kind"] == "bridge" else 8
        i, j = int(q["s0"] * 2) - far, int(q["s1"] * 2) + far
        raw[i:j + 1] = np.interp(np.arange(i, j + 1), [i, j], [np.median(raw[i - 8:i + 1]), np.median(raw[j:j + 9])])
        base[i:j + 1] = 0.05
    w = base
    for _ in range(12):
        z = smooth_ring(raw[:, None], w, 4e9)[:, 0]
        w = base / (1 + ((raw - z) / 0.5) ** 2) ** 2
    # a bridge is as long as the gap under it
    for q in spans:
        if q["kind"] == "bridge":
            i, j = int(q["s0"] * 2), int(q["s1"] * 2)
            while own[i] < z[i] - 2.0 and q["s0"] - i * 0.5 < 30:
                i -= 1
            while own[j] < z[j] - 2.0 and j * 0.5 - q["s1"] < 30:
                j += 1
            q["s0"], q["s1"] = i * 0.5, j * 0.5
    return z, raw


def step3(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bends(p, z, foot, lake, kurokami):
    """The lettered bends and the turns without a letter: 21.. down (28 of more than 95 degrees), 1..20 up.

    Up: 黒髪平 is said to lie between れ (17) and そ (18), and 明智平 at the last great bend, so ね (20) is put there. From
    the foot to the car park of 黒髪平 there are 17 turns of more than 75 degrees. For そ and つ the two greatest turns
    between the two places are taken; where their signs really stand I do not know."""
    _, k = headings(p)
    down, up, rest = [], [], []
    for i, m, j, deg in turns(p, 75):
        s = m * 0.5
        if s < foot[0] - 20 and abs(deg) > 95:
            down.append((i, m, j, deg))
        elif foot[1] < s < lake - 60:
            up.append((i, m, j, deg))
    low, high = [t for t in up if t[1] * 0.5 < kurokami], [t for t in up if t[1] * 0.5 > kurokami]
    top = sorted(sorted(high[:-1], key=lambda t: -abs(t[3]))[:2]) + high[-1:]
    rest = [t for t in high if t not in top]
    up = low + top
    assert len(down) == 28 and len(up) == 20, (len(down), len(up))
    one = lambda i, m, j, deg: {"s0": i * 0.5, "s": m * 0.5, "s1": j * 0.5, "turn": round(deg),
                                "r": round(1 / float(np.abs(k[i:j + 1]).max()), 1), "z": round(float(z[m]), 1)}
    return [{"n": n, "kana": KANA[n - 1], **one(*t)} for n, t in [*enumerate(down, 21), *enumerate(up, 1)]], [one(*t) for t in rest]


def widths(p, foot):
    """Half the asphalt's width, the middle of the (left) lane from the centre line and how much of a two-lane road it is, every 0.5 m."""
    _, k = headings(p)
    n, s = len(p), np.arange(len(p)) * 0.5
    ring = lambda a, w: np.convolve(np.concatenate([a[-w:], a, a[:w]]), np.ones(2 * w + 1) / (2 * w + 1), "valid")
    ex = WIDEN * step3(0, 1, np.minimum(1, 1.25 * ring(step3(1 / 34, 1 / 11, np.abs(ring(k, 8))), 22)))
    two = step3(foot[1] + 4, foot[1] + 44, s) * (1 - step3(n / 2 - 48, n / 2 - 6, s))
    room = (1 - two) * LANE / 2 + two * LANE2 + ex            # from the centre line to the edge line
    return room + (1 - two) * SHOULDER + two * SHOULDER2, two * room / 2, two


def lanes_of(p, off, foot, lake, curves):
    """The lanes as keisim's lane_graph: down one, up two (in pieces: no lane change in a bend), along the lake one."""
    th, _ = headings(p)
    n = len(p)
    q = lambda s0, s1, k: [[round(float(v), 3) for v in p[i % n] + k * off[i % n] * np.array([-math.sin(th[i % n]), math.cos(th[i % n])])]
                           for i in np.linspace(round(s0 * 2), round(s1 * 2), int(round(s1 - s0)) + 1).round().astype(int)]
    lanes, conns, joints, where = [], [], [], []

    def lane(s0, s1, k, index, of, to, sib=None):
        L = {"id": len(lanes), "kind": "road", "road": 0, "from": of, "to": to, "index": index, "n": 1 if sib is None else 2, "sib": [],
             "width": LANE if k == 0 else LANE2, "speed": SPEED, "pts": q(s0, s1, k), "links": [], "signal": None}
        lanes.append(L)
        where.append([s0, s1])
        return L

    def joint(s, arms=2):
        joints.append({"id": len(joints), "pos": [round(float(v), 2) for v in p[int(s * 2) % n]], "radius": 8.0, "arms": arms, "signalized": False,
                       "phases": 0, "green": 8.0, "yellow": 2.5, "allred": 1.5, "offset": 0.0})
        return len(joints) - 1

    def conn(a, b, s0, s1, k, turn="straight"):
        conns.append({"from": a["id"], "to": b["id"], "junction": a["to"], "turn": turn, "speed": SPEED, "pts": q(s0, s1, k), "yields": [], "wait": None})
        return conns[-1]
    end = n / 2
    top, foot_j = joint(0), joint(foot[1])
    first = lane(6, foot[1] + 2, 0, 0, top, foot_j)
    # the ascent: straight pieces, on which the others change lanes, and bends
    cuts, s = [], foot[1] + 46
    for i, _m, j, _d in [t for t in turns(p, 45) if foot[1] < t[1] * 0.5 < lake - 40]:
        a, b = i * 0.5 - 10, j * 0.5 + 10
        if a - s > 80:
            cuts += [(s, a, True), (a, b, False)]
        elif cuts and not cuts[-1][2]:
            cuts[-1] = (cuts[-1][0], b, False)
        else:
            cuts.append((s, b, False))
        s = b
    last = lake - 22
    cuts.append((s, last, last - s > 80))
    prev, at = [first, first], foot_j
    for m, (a, b, free) in enumerate(cuts):
        a0, b0 = a + (2 if m else 0), b - (2 if m < len(cuts) - 1 else 0)
        to = joint(b, 3 if m == len(cuts) - 1 else 2)
        pair = [lane(a0, b0, 1, 0, at, to, True), lane(a0, b0, -1, 1, at, to, True)]
        for x, y in (pair, pair[::-1]):
            if free:
                x["sib"], x["links"] = [y["id"]], [[y["id"], 0.0, round(b0 - a0, 3), 0.0, None]]
        for x, y, k in zip(prev, pair, (1, -1)):
            conn(x, y, foot[1] + 2 if m == 0 else a - 2, a0, k)
        prev, at = pair, to
    along = lane(lake + 24, end - 52, 1, 0, at, top)
    left = conn(prev[0], along, last, lake + 24, 1, "right")
    right = conn(prev[1], along, last, lake + 24, 1, "right")
    # the right lane goes over into the left one behind the corner and gives way there
    m = len(right["pts"])
    for i in range(m):
        s = last + i
        j, k = int(round(s * 2)) % n, -1 + 2 * step3(0.35, 1.0, i / (m - 1))
        right["pts"][i] = [round(float(v), 3) for v in p[j] + k * off[j] * np.array([-math.sin(th[j]), math.cos(th[j])])]
    d = np.hypot(*(np.array(right["pts"])[:, None] - np.array(left["pts"])[None]).transpose(2, 0, 1))
    near = np.argwhere(d < 2.6)[0]
    right["yields"] = [[conns.index(left), round(float(arc(np.array(right["pts"]))[-1]), 3), round(float(arc(np.array(left["pts"]))[-1]), 3)]]
    right["wait"] = round(max(0.0, float(near[0]) - 1.0), 3)
    conn(along, first, end - 52, end + 6, 1)
    return lanes, conns, joints, where


def grids(sheets):
    head, body = {}, b""
    for name, (x0, y0, x1, y1, step, q) in GRIDS.items():
        w, h = int(round((x1 - x0) / step)) + 1, int(round((y1 - y0) / step)) + 1
        x, y = np.meshgrid(x0 + step * np.arange(w), y1 - step * np.arange(h))
        g = sheets[name](x, y)
        for up in ("mid", "far"):
            g = np.where(np.isfinite(g), g, sheets[up](x, y))
        v = np.round(g / q).astype(np.int32)
        d = np.diff(v, axis=1, prepend=0)
        assert np.abs(d).max() < 32768, name
        head[name] = {"x0": x0, "y1": y1, "w": w, "h": h, "step": step, "q": q}
        body += d.astype("<i2").tobytes()
    line = json.dumps(head).encode()
    line += b" " * (-(len(line) + 1) % 2) + b"\n"          # the numbers start at an even byte
    return gzip.compress(line + body, 9, mtime=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", ".gsi_tiles"), help="where the elevation tiles are kept")
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "towns"))
    args = ap.parse_args()
    sheets = {k: Sheet(kind, z, box, args.cache) for k, (kind, z, box) in SHEETS.items()}
    p, raw_p, spans, foot, lake, kurokami = road_line()
    z, raw_z = road_height(p, spans, sheets["near"], sheets["mid"])
    curves, plain = bends(p, z, foot, lake, kurokami)
    half, off, two = widths(p, foot)
    lanes, conns, joints, where = lanes_of(p, off, foot, lake, curves)
    lo, hi = p.min(0) - 60, p.max(0) + 60
    hw = LANE / 2 + SHOULDER
    m = int(round(len(p) / 8))                                # a value every 4 m or so, evenly round the ring
    r2 = lambda a: [round(float(v), 2) for v in np.interp(np.arange(m) * len(p) / m, np.arange(len(p) + 1), np.append(a, a[0]))]
    town = {
        "format": "keisim-town", "version": 1, "seed": 7401, "style": "irohazaka", "name": f"irohazaka_{VERSION}",
        "credit": "© OpenStreetMap contributors (ODbL 1.0); 国土地理院 標高タイル（基盤地図情報数値標高モデル）を加工して作成",
        "origin": [0.0, 0.0], "bbox": [round(float(v), 1) for v in (*lo, *hi)],
        "cfg": {"lane_width": LANE, "shoulder": SHOULDER, "sidewalk_width": 0.0, "road_half_width": hw, "walk_outer": hw,
                "left_hand_traffic": True, "speed_limit": SPEED, "signal_mode": "two_phase", "stop_line_setback": 5.0},
        "roads": [{"id": 0, "a": 0, "b": 0, "length": len(p) * 0.5, "kind": "residential", "lane_width": LANE,
                   "shoulder": SHOULDER, "sidewalk": 0.0, "half_width": hw, "walk_outer": hw, "speed_limit": SPEED,
                   "center_line": "none", "edge_line": "lane", "oneway": True, "closed": True,
                   "center": [[round(float(x), 3), round(float(y), 3)] for x, y in p[::2]]}],
        "junctions": joints, "signals": [], "buildings": [], "trees": [], "parcels": [], "far_town": False,
        "lane_graph": {"lanes": lanes, "conns": conns},
        "iroha": {"z": r2(z), "half": r2(half), "off": r2(off), "foot": list(foot), "lake": lake, "spans": spans, "lanes": where,
                  "curves": curves, "turns": plain},
    }
    path = os.path.join(args.out, f"town_irohazaka_{VERSION}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(town, f, ensure_ascii=False, separators=(",", ":"))
    blob = grids(sheets)
    with open(os.path.join(args.out, f"irohazaka_{VERSION}.bin"), "wb") as f:
        f.write(blob)
    g = np.gradient(z, 0.5) * 100
    d2 = lambda a, b: np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
    away = d2(p[::20], raw_p[::2]).min(1)
    q = p[::4]
    gap = d2(q, q)
    t = np.arange(len(q))
    back = np.abs(t[:, None] - t)
    gap[np.minimum(back, len(q) - back) < 16] = 99           # (32 m along the road: the other leg of a bend)
    i, j = np.unravel_index(gap.argmin(), gap.shape)
    own = np.ones(len(p), bool)
    for x in spans:
        own[int(x["s0"] * 2) - 8:int(x["s1"] * 2) + 9] = False
    print(f"{path}: {len(p) * 0.5 / 1000:.2f} km, {z.min():.0f} - {z.max():.0f} m, turn at {foot[0]:.0f} m, up from {foot[1]:.0f} m, lake {lake:.0f} m, "
          f"{len(lanes)} lanes; {os.path.getsize(path) / 1e3:.0f} + {len(blob) / 1e3:.0f} kB")
    for name, a, b, cs in (("down", 110, foot[0] - 60, curves[:28]), ("up", foot[1], lake - 30, curves[28:])):
        a, b = int(a * 2), int(b * 2)
        print(f"{name}: {cs[0]['kana']}..{cs[-1]['kana']} ({len(cs)}), tightest {min(c['r'] for c in cs)} m, slope {g[a:b].mean():.1f} % "
              f"({g[a:b].min():.1f} .. {g[a:b].max():.1f} %); off the survey by {np.abs(z - raw_z)[a:b][own[a:b]].mean():.2f} m, "
              f"{np.abs(z - raw_z)[a:b][own[a:b]].max():.2f} m at most")
    print(f"off the map by {away.mean():.2f} m on average, {away.max():.2f} m at most; closest legs {gap.min():.1f} m at {i * 2}/{j * 2} m; slope "
          f"{g.min():.1f} .. {g.max():.1f} % anywhere")
    for x in spans:
        i, j = int(x["s0"] * 2), int(x["s1"] * 2)
        print(f"  {x['kind']} {x['name']} {x['s0']:.0f}-{x['s1']:.0f} m, {z[i]:.1f} -> {z[j]:.1f} m")


if __name__ == "__main__":
    main()
