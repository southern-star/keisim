#!/usr/bin/env python3
"""レインボーブリッジ: the upper deck of the bridge and its approaches for KeiSim Next (web/next, ?place=rainbow).

    uv run scripts/export_rainbow.py --cache data/plateau     # -> web/towns/town_rainbow_v1.json and web/towns/rainbow_v1.bin

The road begins in the tunnel of the 湾岸線 under the harbour, runs along its trench, leaves it at 有明 by the ramp to the 首都高
11号台場線, and goes round the north of お台場, past the entrance of 台場 and over the bridge to the junction at 芝浦: 5.5 km one way.
Its course and its lanes are OpenStreetMap's (data/osm/osm_rainbow.json), its
height, the width of the decks, the towers, the piers, the other viaducts and the houses are those of PLATEAU's 3D city model
(23 files of 港区, 江東区 and 中央区, 2025: not in git, see MESHES), what stands along the road was looked up in a driving video
(rainbow_survey.py). Map and model are a metre or so apart and the model's deck is made of flat pieces, so the line and the
height are smoothed to what one can drive on.

The model's upper deck is left out of what is written, and so is the whole hanging part of the bridge: web/next builds these
from the numbers here, finer than the model has them. The lower deck of the model leans by 5 m across the bridge; there it is
taken to run a fixed height below the upper one.

The other roads of the junction get a line of their own each (SIDES): the 湾岸線 both ways, the ramp from the east that comes to ours,
and the one from 台場 down to the 湾岸線. They are only driven by the other cars. The height of the roads in the trench and of these
was read off the model by hand every 20 m; in the tunnel, of which the data show nothing but the mouth, it is made up, and so is
how the lanes are marked where the roads part and meet.

Beyond the box of the map the shore and the 湾岸線 go on straight, with houses made up by web/next.

The JSON is a keisim-town with one road (one way, open) and the lanes of a lane_graph, and "bay": along the road, every STEP
metres, its height (z), how far the walls stand (left, right), the other carriageway (oz: height, od: offset) and the ramp of
the entrance; beside the first part where the lanes of the 湾岸線 (eo) and the lane from the east (jo) lie, and what is between the
two ways (fill); the edge of the trench (hole); the other roads (sides: center, z, l, r); the axis and the measures of the bridge. The .bin is gzip: a JSON line about its parts, then the parts: triangles of
the structures and of the high houses, the other houses as outlines with heights, the shore, and maps of what covers the ground.

Map data (c) OpenStreetMap contributors, ODbL 1.0. 3D city model: 国土交通省 PLATEAU, CC BY 4.0 (processed).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import pickle
import re
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from scripts import rainbow_survey as V  # noqa: E402
from scripts.export_irohazaka import arc, resample, whittaker  # noqa: E402

VERSION = "v1"
ORG = (35.6365, 139.7650)             # latitude, longitude of the plan's (0, 0)
BOX = (-1230.0, -1340.0, 2040.0, 1560.0)      # the box of the map
MESHES = {"bldg": "53393650 53393651 53393652 53393660 53393661 53393662 53393670 53393671 53393672",
          "brid": "53393651 53393652 53393660 53393661 53393662 53393670 53393672",
          "tran": "53393651 53393652 53393660 53393661 53393662 53393670", "wtr": "533936"}
# the ways of the map in order (a pair: the way and how many of its points): ours out of the 東京港トンネル and towards 芝浦, the other one
# towards 有明, the ramp of the 台場 entrance
WAYS = [1120936394, 1120936395, (266086989, 4), 4848757, 45019020, 202805895, 316305907, 316305910, 749205416, 45021992, 1219615734, 1219615735]
OTHER = [45021974, 813455520, 749205425, 4847506, 316305908, 316305909, 45019025, 202805893]
RAMP = [4847509, 820103843]
MOUTH = -1134                         # s where the map's line begins: the mouth of the tunnel. (s = 776 is where the two ramps of 有明JCT meet)
S0, S1 = -1400, 4560                  # the part of the line that is built; s of the town = s of the map's line - S0. Before MOUTH: straight on into the tunnel
START, FINISH = -1330, 4165           # where the car starts, and where the way is over
# The other roads of the junction, each with a line of its own: the 湾岸線 both ways, the ramp from the east that joins ours, and the one from
# 台場 down to the 湾岸線 towards the tunnel. ways, from .. to (m along them), lanes, and tables along them: shift of the middle of the
# lanes from the map's line (+ left), height, from there to the walls left and right. more: metres it goes on straight beyond the map
NOSE, NOSE2 = 5, 590                  # where our ramp leaves the 湾岸線, where the ramp from the east comes to ours
MERGE2 = (735, 805)                   # where its lane goes over into ours
SIDES = {
    "E": {"ways": [1120936394, 1120936395, 266086989, 405795846, 45019024], "from": 1139, "more": 560, "lanes": 3,
          "shift": [(1139, -1.75), (1200, -1.75), (1380, 0)],
          "z": [(1140, .95), (1160, 1.3), (1180, 2.0), (1200, 3.2), (1220, 4.3), (1240, 5.0), (1260, 5.3), (1300, 5.5), (1360, 5.8), (1420, 6.0), (1460, 6.3),
                (1480, 6.8), (1500, 7.3), (1540, 8.3), (1580, 9.3), (1620, 10.3), (1680, 11.3), (1720, 11.8), (1760, 12.3), (1800, 12.9), (1820, 13.2), (1840, 13.1),
                (1900, 12.4), (1940, 12.0), (1980, 11.2), (2000, 10.6), (2040, 10.1), (2070, 9.6)],
          "l": [(1139, 6.2), (1380, 6.2), (1430, 6.9)], "r": [(1139, 6.2)]},
    "W": {"ways": [45019022, 4853042, 405795844, 1120936396, 1120936397, 888066407], "from": 0, "before": 560, "more": 266, "lanes": 3,
          "shift": [(0, -.5), (700, -.5), (1000, .6), (1200, 1.1)],
          "z": [(0, 9.0), (20, 9.5), (40, 10.1), (60, 10.3), (80, 10.8), (100, 11.6), (120, 12.0), (160, 12.6), (200, 13.1), (240, 13.4), (280, 13.1), (320, 12.3),
                (360, 11.5), (420, 10.7), (460, 9.7), (500, 8.8), (520, 8.3), (560, 7.3), (600, 6.4), (660, 5.8), (720, 5.6), (780, 5.3), (800, 5.0), (820, 4.2),
                (840, 3.2), (860, 2.3), (880, 1.4), (900, 1.1), (940, .6), (960, .3), (980, -.1), (1000, -.5), (1040, -1.2), (1080, -2.0), (1100, -2.2), (1200, -2.5)],
          "l": [(-150, 6.2), (-60, 9.2), (0, 14.4), (26, 14.4), (29, 6.2), (865, 6.2), (874, 12.6), (960, 11.4), (1060, 10.3), (1110, 7.5), (1140, 6.3)], "r": [(0, 6.2)]},
    "J": {"ways": [45019021], "from": 24, "lanes": 1, "shift": [(0, .9), (240, 0), (300, -1.2), (340, -2.4), (380, -1.0), (420, -.3), (500, .2), (580, .2)],
          "z": [(0, 9.0), (24, 9.7), (40, 10.0), (60, 10.4), (80, 10.9), (100, 11.6), (120, 12.7), (140, 14.0), (160, 15.3), (180, 16.7), (200, 18.1), (220, 19.4),
                (240, 20.7), (260, 22.0), (280, 23.3), (300, 24.7), (320, 25.9), (340, 26.8), (360, 27.6), (380, 28.2), (400, 28.7), (420, 29.0), (460, 29.0),
                (480, 28.7), (600, 28.7)],
          "l": [(0, 3.7), (260, 3.7), (330, 5.0), (420, 5.2), (500, 4.0), (600, 3.8)], "r": [(0, 3.7), (260, 3.7), (330, 5.0), (420, 5.2), (500, 4.0), (600, 3.8)]},
    "K": {"ways": [4848758, 45019019], "from": 440, "to": 773, "lanes": 2, "shift": [(0, -.2), (700, -.2)],
          "z": [(440, 20.5), (460, 19.4), (480, 18.1), (500, 16.7), (520, 15.4), (540, 14.0), (560, 12.6), (580, 11.3), (600, 10.0), (620, 8.5), (640, 7.0), (660, 5.7),
                (680, 4.7), (700, 3.8), (720, 2.9), (740, 2.1), (766, 1.5), (773, 1.4)], "l": [(440, 4.2)], "r": [(440, 4.2)]},
}
# heights of our own road as far as the junction: in the trench those of the model's roads (tran, LOD3), on the ramp those of its deck. Before
# s = -950 nothing is known: down to the tunnel at 3.5 %
Z_OURS = [(-1400, -16.45), (-1134, -7.15), (-1054, -4.35), (-1004, -3.1), (-954, -2.6), (-934, -2.5), (-894, -2.2), (-634, -2.2), (-574, -2.1), (-534, -2.4), (-474, -2.6),
          (-374, -2.5), (-254, -2.4), (-194, -2.3), (-154, -1.9), (-134, -1.5), (-114, -1.2), (-94, -.8), (-74, -.5), (-54, -.1), (-34, .15), (-14, .5), (6, 1.2),
          (26, 2.1), (46, 3.2), (66, 4.6), (86, 6.0), (106, 7.4), (126, 8.7), (146, 10.0), (166, 11.6), (186, 13.1), (206, 14.5), (226, 16.0), (246, 17.3),
          (266, 18.6), (286, 19.7), (306, 20.8), (326, 22.0), (346, 23.1), (366, 24.0), (386, 24.6), (406, 25.2), (426, 26.0), (446, 26.6), (466, 27.0), (486, 27.5),
          (506, 28.3), (526, 29.0), (546, 29.4), (566, 29.3), (586, 29.1), (606, 29.3), (640, 29.4)]
OTHER_S = (650, 3790)                 # the other carriageway beside ours (beyond, it goes under it)
RAMP_S = (1560, 2130)
DATA_END = 4290                       # the model's deck ends here
STEP = 5
SPEED = round(40 / 3.6, 4)
# measured across the model's deck (outer edges), left (+) and right (-) of the map's line: where both ways share a deck the middle
# between them, elsewhere our own deck. (s, left edge, right edge, 1: shared)
DECK = [(840, 4.6, -16.1, 1), (880, 4.0, -14.4, 1),
        (920, 4.8, -13.6, 1), (960, 5.5, -13.0, 1), (1000, 5.0, -13.2, 1), (1060, 5.4, -12.8, 1), (1120, 4.8, -13.4, 1), (1180, 5.3, -13.2, 1),
        (1240, 5.6, -13.0, 1), (1300, 5.9, -12.6, 1), (1360, 5.6, -12.9, 1), (1420, 4.9, -13.2, 1), (1480, 5.2, -13.4, 1), (1560, 5.4, -13.4, 1),
        (1620, 4.7, -13.5, 1), (1680, 4.4, -14.0, 1), (1740, 4.4, -14.2, 1), (1800, 4.5, -14.1, 1), (1860, 4.8, -13.7, 1), (1900, 11.0, -20.0, 1),
        (1940, 9.6, -20.5, 1), (1980, 9.0, -20.4, 1), (2020, 8.5, -19.7, 1), (2060, 7.7, -18.1, 1), (2100, 6.3, -16.4, 1), (2140, 5.9, -14.9, 1),
        (2180, 5.6, -15.6, 1), (2240, 6.1, -17.3, 1), (2320, 6.0, -17.4, 1), (2400, 6.2, -17.7, 1), (2500, 6.0, -17.9, 1), (2600, 5.9, -18.0, 1),
        (2700, 5.7, -18.1, 1), (2800, 5.6, -18.3, 1), (2900, 5.4, -18.5, 1), (2960, 5.2, -18.6, 1), (3000, 5.4, -18.2, 1), (3040, 5.8, -15.9, 1),
        (3080, 5.2, -17.1, 1), (3140, 4.8, -16.8, 1), (3200, 4.7, -17.2, 1), (3260, 3.9, -15.0, 1), (3320, 3.9, -14.7, 1), (3400, 4.0, -14.5, 1),
        (3480, 4.2, -14.4, 1), (3540, 4.4, -14.3, 1), (3620, 4.8, -5.1, 0), (3660, 4.35, -5.3, 0), (3700, 4.05, -5.4, 0), (3760, 3.85, -5.5, 0),
        (3820, 3.65, -5.6, 0), (3860, 4.2, -5.9, 0), (3900, 6.2, -4.9, 0), (3940, 6.3, -3.7, 0), (3980, 8.0, -3.5, 0), (4000, 8.3, -4.3, 0),
        (4040, 7.4, -5.2, 0), (4080, 5.9, -7.0, 0), (4100, 5.4, -6.4, 0), (4140, 5.3, -4.9, 0), (4200, 5.0, -4.8, 0), (4260, 4.6, -4.8, 0),
        (4560, 4.7, -4.7, 0)]
# before that: how far the line between our two lanes lies to the left of the map's
MID = [(-1400, 0), (206, 0), (266, .4), (326, .5), (386, .5), (426, .1), (526, .1), (566, .5), (606, .7), (640, 1.1), (700, 1.5), (740, 2.1), (770, 2.6), (795, 2.5), (820, 1.0)]
BRIDGE = (2199.0, 2998.0)             # from anchorage to anchorage
# from the middle of our two lanes to the wall on the left, where there is more than the shoulder: the trench, the bend of the junction, the lane
# of the entrance, the lay-by of 芝浦, the wide bend
WIDE_L = [(-1400, 4.9), (-1140, 4.9), (-1120, 6.2), (-600, 6.1), (-580, 4.6), (-560, 4.6), (-540, 6.4), (-250, 6.8), (-215, 4.6), (-195, 0), (330, 0), (370, 5.7), (500, 5.6), (560, 0), (1310, 0), (1880, 0), (1886, 10.4), (1925, 9.0), (1960, 8.7), (2060, 7.8),
          (2130, 5.0), (2150, 0), (3630, 0), (3665, 8.6), (3720, 9.0), (3860, 8.6), (3900, 5.6), (3960, 5.6), (4040, 5.9), (4100, 5.4), (4200, 0), (4560, 0)]
WIDE_R = [(-1400, 0), (330, 0), (370, 5.4), (500, 5.4), (560, 0), (3930, 0), (3990, 5.6), (4050, 5.9), (4100, 5.4), (4180, 0), (4560, 0)]
RAMP_D = [(1700, 15.45), (1740, 15.45), (1760, 15.25), (1780, 14.85), (1800, 14.0), (1820, 12.45), (1840, 11.45), (1860, 10.05), (1880, 8.8)]
KY = 111132.92 - 559.82 * math.cos(2 * math.radians(ORG[0])) + 1.175 * math.cos(4 * math.radians(ORG[0]))
KX = 111412.84 * math.cos(math.radians(ORG[0])) - 93.5 * math.cos(3 * math.radians(ORG[0]))


# ---------------------------------------------------------------------- reading
def tag(t):
    return t.rsplit("}", 1)[-1]


def polygons(path):
    """Every feature of a file: (height [m], [(level of detail, a hole?, ring n x 3)])."""
    with gzip.open(path) as f:
        for _, e in ET.iterparse(f, events=("end",)):
            if tag(e.tag) != "cityObjectMember":
                continue
            out, high = [], 0.0
            for c in e.iter():
                if tag(c.tag) == "measuredHeight" and c.text:
                    high = float(c.text)

            def walk(x, lod, hole):
                n = tag(x.tag)
                m = re.match(r"lod(\d)", n)
                if m:
                    lod = int(m.group(1))
                if n == "interior":
                    hole = True
                if n == "posList" and x.text:
                    a = np.array(x.text.split(), float).reshape(-1, 3)
                    out.append((lod, hole, np.column_stack([(a[:, 1] - ORG[1]) * KX, (a[:, 0] - ORG[0]) * KY, a[:, 2]])))
                    return
                for c in x:
                    walk(c, lod, hole)
            walk(e[0], -1, False)
            yield high, out
            e.clear()


def read(cache, kind, memo):
    path = memo and os.path.join(memo, f"rainbow_{kind}.pkl")
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    out = []
    for code in MESHES[kind].split():
        found = glob.glob(os.path.join(cache, f"{code}_{kind}_6697_op.gml.gz"))
        if not found:
            sys.exit(f"{code}_{kind}_6697_op.gml.gz is not in {cache} (see data/osm/README.md)")
        out += list(polygons(found[0]))
    if path:
        with open(path, "wb") as f:
            pickle.dump(out, f)
    return out


def triangles(feats, lod):
    """All faces of that level as triangles (most of them are triangles already)."""
    return np.array([t for _, q in feats for l, h, r in q if l == lod and not h for t in ears(r)])


def ears(ring):
    """A flat face with any number of corners (its first one repeated at the end) as triangles, by cutting off its ears. Holes stay closed."""
    p = np.asarray(ring[:-1], float)
    if len(p) < 4:
        return [p] if len(p) == 3 else []
    n = np.cross(p - p[0], np.roll(p, -1, axis=0) - p[0]).sum(0)
    k = int(np.abs(n).argmax())
    q = p[:, [(k + 1) % 3, (k + 2) % 3]] * (1, 1 if n[k] > 0 else -1)      # seen from its front
    left, out = list(range(len(p))), []

    def turn(a, b, c):
        return (q[b, 0] - q[a, 0]) * (q[c, 1] - q[a, 1]) - (q[c, 0] - q[a, 0]) * (q[b, 1] - q[a, 1])
    while len(left) > 3:
        for i in range(len(left)):
            a, b, c = left[i - 1], left[i], left[(i + 1) % len(left)]
            w = turn(a, b, c)
            if w > 1e-9 and any(turn(a, b, j) >= 0 and turn(b, c, j) >= 0 and turn(c, a, j) >= 0 for j in left if j not in (a, b, c) and np.abs(q[j] - q[[a, b, c]]).sum(1).min() > 1e-6) or w < -1e-9:
                continue
            break
        if w > 1e-9:
            out.append(p[[a, b, c]])
        left.remove(b)
    return out + [p[left]]


class Surface:
    """The faces one can stand on, for asking the heights over a place."""

    def __init__(self, tri, cell=20.0):
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ok = n[:, 2] > 0.6 * np.linalg.norm(n, axis=1)
        self.t, self.c, self.g = tri[ok], cell, {}
        lo, hi = np.floor(self.t[..., :2].min(1) / cell).astype(int), np.floor(self.t[..., :2].max(1) / cell).astype(int)
        for k, (a, b) in enumerate(zip(lo, hi)):
            for i in range(a[0], b[0] + 1):
                for j in range(a[1], b[1] + 1):
                    self.g.setdefault((i, j), []).append(k)

    def at(self, x, y):
        out = []
        for k in self.g.get((int(math.floor(x / self.c)), int(math.floor(y / self.c))), ()):
            a, b, c = self.t[k]
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(det) < 1e-9:
                continue
            u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / det
            v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / det
            if u >= 0 and v >= 0 and u + v <= 1:
                out.append(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]))
        return out


# ---------------------------------------------------------------------- the road
def tab(rows, s, k=1):
    a = np.array([r[:k + 1] for r in rows], float)
    return np.interp(s, a[:, 0], a[:, k])


def step3(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def normals(p):
    t = np.gradient(p, axis=0)
    t /= np.hypot(*t.T)[:, None]
    return np.column_stack([-t[:, 1], t[:, 0]])


def offset(p, d):
    return p + normals(p) * np.asarray(d, float)[:, None]


def project(p, q):
    """For every point of q: (index along the line p, metres to its left)."""
    n = normals(p)
    i = np.array([int(np.argmin(((p - a) ** 2).sum(1))) for a in q])
    return i, ((q - p[i]) * n[i]).sum(1)


def road(osm, surf):
    """The line between our two lanes, a point a metre, and what lies along it."""
    node = {e["id"]: ((e["lon"] - ORG[1]) * KX, (e["lat"] - ORG[0]) * KY) for e in osm if e["type"] == "node"}
    way = {e["id"]: e for e in osm if e["type"] == "way"}

    def chain(ids):
        out = []
        for w in ids:
            w, m = w if isinstance(w, tuple) else (w, None)
            n = way[w]["nodes"][:m]
            assert not out or out[-1] == n[0], w
            out += n[1:] if out else n
        return np.array([node[i] for i in out])

    def longer(q, before, more):
        """The line q (a point a metre) going on straight at its ends."""
        a, b = q[0] - q[12], q[-1] - q[-13]
        return np.concatenate([q[0] + a / np.hypot(*a) * np.arange(before, 0, -1)[:, None], q, q[-1] + b / np.hypot(*b) * np.arange(1, more + 1)[:, None]])
    base = longer(resample(chain(WAYS), 1.0), MOUTH - S0, 0)[:S1 - S0 + 1]
    s = np.arange(S0, S0 + len(base), dtype=float)
    base = whittaker(base, np.ones(len(base)), 3e4)
    hung = lambda x: step3(BRIDGE[0] - 40, BRIDGE[0] + 25, x) * (1 - step3(BRIDGE[1] - 8, BRIDGE[1] + 60, x))
    near = V.WALL / 2 + 0.1 + V.SHOULDER[1] + V.LANE + 0.05
    # where our middle lies, by what the deck says at the measured places
    rows = [(a, (l + r) / 2 + near + float(hung(a)) * (6.5 - near) if both else r + V.WALL + V.SHOULDER[1] + V.LANE if a < 3890 else (l + r) / 2)
            for a, l, r, both in DECK]
    rows = MID + rows
    hung = hung(s)
    mid = whittaker(tab(rows, s), np.ones(len(s)), 3e7)
    p = whittaker(base + normals(base) * mid[:, None], np.ones(len(base)), 3e5)
    left = np.maximum(V.LANE + V.SHOULDER[0] + hung * (V.SHOULDER_BRIDGE[0] - V.SHOULDER[0]), tab(WIDE_L, s))
    right = np.maximum(V.LANE + V.SHOULDER[1] + hung * (V.SHOULDER_BRIDGE[1] - V.SHOULDER[1]), tab(WIDE_R, s))

    # the 湾岸線 on our right as far as the nose (eo: the line left of its middle lane, from ours), then the lane that comes from the east
    east = resample(chain(SIDES["E"]["ways"]), 1.0)
    i, d = project(p, east)
    k = np.argsort(i)
    k = k[(i[k] > MOUTH - S0 + 5) & (i[k] < NOSE + 60 - S0)]
    eo = whittaker(np.interp(np.arange(len(p)), i[k], d[k]) * (s > -262), np.ones(len(p)), 3e4) * (s > -262)
    right = np.where(s <= NOSE, np.where(s < MOUTH, 7.9, 8.0) - np.minimum(eo, 0), right)
    jo = tab([(NOSE2, 0), (NOSE2 + 50, .62), (NOSE2 + 90, .97), (NOSE2 + 110, 1)], s)

    def level(q, want, tol, lam, first=None, trust=None):
        """Height of the model's deck along the points q (every STEP metres), smoothed: near what is expected there."""
        z, w = np.zeros(len(q)), np.zeros(len(q))
        last = first
        for i, (x, y) in enumerate(q):
            c = [h for h in surf.at(x, y) if abs(h - (want[i] if want is not None else last)) < tol]
            if c:
                ref = want[i] if want is not None else last
                z[i], w[i] = min(c, key=lambda h: abs(h - ref)), 1
                last = z[i]
        k = np.flatnonzero(w)
        z = np.interp(np.arange(len(q)), k, z[k])
        return whittaker(z, np.maximum(w * (1 if trust is None else trust), 1e-3), lam), z, w
    # by the nose of the entrance the model's deck goes up a step of 3 m in 20 m: no road does that
    step = lambda m: np.where((m > 1790) & (m < 1990), 0.02, 1)
    at = np.arange(0, len(p), STEP)
    known = at[at + S0 >= 640]
    _, raw, w = level(p[known], None, 3.5, 2e4, 29.0)
    raw = np.r_[tab(Z_OURS, at[at + S0 < 640] + S0), raw]
    w = np.r_[np.ones(len(raw) - len(w)), w]
    trust = np.maximum(w * step(at + S0), 1e-3) * np.where(at + S0 < 640, 20, 1)
    z = whittaker(raw, trust, 2e4)
    end = (DATA_END - S0) // STEP
    fall = (z[end] - z[end - 4]) / 4 * np.exp(-np.arange(len(z) - end) / 6.0)      # beyond the model the road comes to run level
    z[end:] = z[end] + np.concatenate([[0], np.cumsum(fall[:-1])])
    # the other carriageway
    o = resample(chain(OTHER), 1.0)
    i, d = project(p, o)
    k = np.argsort(i)
    k = k[(i[k] > 0) & (i[k] < len(p) - 1)]
    od = np.interp(np.arange(len(p)), i[k], d[k])
    beside = -(2 * near + hung * (13.0 - 2 * near))
    apart = 1 - step3(700, 850, s) + step3(3540, 3640, s)
    od = whittaker(beside * (1 - apart) + (od + 0.9) * apart, np.ones(len(p)), 3e3)
    q = p + normals(p) * od[:, None]
    zi = np.interp(np.arange(len(p)), at, z)
    lo, hi = OTHER_S
    j = np.arange(lo - S0, hi - S0 + 1, STEP)
    oz, oraw, ow = level(q[j][::-1], None, 3.0, 2e4, 25.2, step(j[::-1] + S0))
    oz = oz[::-1]
    # the ramp of the entrance: the model's from where it comes close, before that the map's
    r = resample(chain(RAMP), 1.0)
    i, d = project(p, r)
    j2 = np.arange(RAMP_S[0], RAMP_S[1] + 1, STEP)
    k = np.argsort(i)
    k = k[(i[k] > 0) & (i[k] < len(p) - 1)]
    far = np.interp(j2 - S0, i[k], d[k])
    lane = V.LANE * 1.5
    rel = tab(RAMP_D, j2) - mid[j2 - S0]
    rel = np.where(j2 < 1700, far + (rel[np.searchsorted(j2, 1700)] - far[np.searchsorted(j2, 1700)]), rel)
    rel = np.where(j2 > 1880, lane + (rel[np.searchsorted(j2, 1880)] - lane) * (1 - step3(1880, 1950, j2)), rel)
    rel = rel - (V.LANE * (step3(2055, 2128, j2)))
    rel = whittaker(rel, np.ones(len(rel)), 3.0)
    rp = p[j2 - S0] + normals(p)[j2 - S0] * rel[:, None]
    on = zi[j2 - S0]
    rz, _, rw = level(rp, np.where(j2 < 1780, on - np.interp(j2, [1560, 1700, 1720, 1740, 1760, 1780], [6, 2.5, 1.4, 0.5, 0, -0.3]), on), 2.2, 2e3)
    rz = np.where(j2 >= 1890, on, rz)
    rz = whittaker(rz, np.where((j2 > 1820) & (j2 < 1890), 0.05, 1), 60.0)
    # ------------------------------------------------------------------ the other roads of the junction
    sides = {}
    top = lambda m, e: zi[m] + e * -0.015      # (deck.js: the asphalt falls to the left where the road is straight)
    for name, Q in SIDES.items():
        a = resample(chain(Q["ways"]), 1.0)[Q["from"]:Q.get("to", 99999)]
        n = Q.get("before", 0)
        a = longer(a, n, Q.get("more", 0))
        m = np.arange(len(a)) + Q["from"] - n
        a = whittaker(a, np.ones(len(a)), 3e4)
        a = whittaker(offset(a, tab(Q["shift"], m)), np.ones(len(a)), 3e4)
        if name == "J":
            i, d = project(p, a)
            a = a[:int(np.argmax(i >= NOSE2 - S0)) + 1]
        h = np.arange(0, len(a), STEP)
        sides[name] = {"p": a, "m": m[:len(a)], "at": h, "z": whittaker(tab(Q["z"], m[h]), np.ones(len(h)), 300.0), "l": tab(Q["l"], m[h]), "r": tab(Q["r"], m[h]),
                       "lanes": Q["lanes"]}
    E, W, J, K = (sides[k] for k in "EWJK")
    # they have our heights where they are one with our road: the 湾岸線 at the nose, its other way in the trench, the ramp from the east where it joins
    i, d = project(p, E["p"][E["at"][:40]])
    E["z"][:40] += (top(i, d) - E["z"][:40]) * (1 - step3(0, 90, E["at"][:40]))
    i, d = project(p, W["p"][W["at"]])
    k = 1 - step3(-900, -560, s[i])
    W["z"] = whittaker(W["z"] * (1 - k) + zi[i] * k, np.ones(len(W["z"])), 100.0)
    i, d = project(p, J["p"][J["at"]])
    k = step3(len(J["p"]) - 90, len(J["p"]) - 1, J["at"])
    J["z"] = J["z"] * (1 - k) + top(i, d) * k
    i, d = project(W["p"], J["p"][J["at"]])
    k = 1 - step3(10, 110, J["at"])
    over = lambda i, d: np.interp(i, W["at"], W["z"]) - 0.015 * np.minimum(d, 11)
    J["z"] = J["z"] * (1 - k) + over(i, d) * k      # it leaves the other way's deck, and the one from 台場 comes down to it
    i, d = project(W["p"], K["p"][K["at"]])
    k = step3(len(K["p"]) - 80, len(K["p"]) - 12, K["at"])
    K["z"] = K["z"] * (1 - k) + over(i, d) * k
    E["w"], J["join"] = np.zeros(len(E["at"])), float(project(p, J["p"][-1:])[1][0])
    # what lies between the walls of the two ways of the 湾岸線: metres from the wall of the one that goes our way to the other's
    def between(q, r, at):
        i, d = project(W["p"], q)      # d: seen along W, its right (-) is towards us
        return np.maximum(0.0, -d - np.interp(i, W["at"], W["r"]) - r - 0.8)[at]
    ours = at[at <= NOSE - S0]
    fill = between(p[:NOSE - S0 + 1], right[:NOSE - S0 + 1], ours)
    E["fill"] = between(E["p"], np.interp(np.arange(len(E["p"])), E["at"], E["r"]), E["at"])
    # the lane from the east beside ours (jo runs from 0 to 1 from where it comes to 1.5 lanes from our middle)
    jo = J["join"] * (1 - jo) - 1.5 * V.LANE * jo
    wide = tab([(NOSE2, 0), (NOSE2 + 10, 3.7), (640, 11.8), (700, 9.5), (740, 6.4), (770, 5.3), (800, 5.0), (822, 5.1), (845, 5.0), (870, 0)], s) + np.where((s >= 640) & (s < 860), mid, 0)
    near2 = np.clip((s - NOSE2) / 50, 0, 1)
    right = np.where((s >= NOSE2) & (s < 640), (4.1 - J["join"]) * (1 - near2) + (11.8 + mid) * near2, np.maximum(right, wide))
    # the hole in the ground for the trench: along the outer walls, closed where the roads have come up to the ground
    k = np.arange(MOUTH - S0, 58 - S0, 4)
    a = offset(p, left + 0.85)[k]
    b = offset(W["p"], np.interp(np.arange(len(W["p"])), W["at"], W["l"]) + 0.85)
    i, _ = project(p, b)
    b = b[(s[i] >= MOUTH) & (W["m"] > 882)][::4][::-1]
    b[0] = offset(W["p"], np.interp(np.arange(len(W["p"])), W["at"], W["l"]) + 0.85)[np.flatnonzero(s[project(p, W["p"])[0]] >= MOUTH)[-1]]
    c = offset(K["p"], np.full(len(K["p"]), 5.05))[(K["m"] > 706)][::4][::-1]
    e = np.array([offset(W["p"], np.full(len(W["p"]), 0.0))[int(np.argmin(np.abs(W["m"] - 828)))], E["p"][1214 - 1139]])
    hole = np.concatenate([a, e[::-1], c[::-1], b[::-1]])
    return {"sides": sides, "eo": eo, "jo": jo, "fill": fill, "hole": hole, "p": p, "s": s, "z": z, "raw": (raw, w), "left": left, "right": right, "od": od, "oz": oz, "ow": ow, "rel": rel, "rz": rz, "rw": rw,
            "base": base, "mid": mid, "zi": zi, "hung": hung}


def lanes_of(R):
    """The lanes as keisim's lane_graph: ours (the three of the trench, of which the left one and a new one go up the ramp; cut where the lanes
    from the east and from the entrance end), those two lanes, the other way's two, and the 湾岸線 beyond the nose and coming towards us."""
    p, n = R["p"], normals(R["p"])
    r3 = lambda q: [[round(float(a), 3), round(float(b), 3)] for a, b in q]
    pts = lambda i, d: r3(p[i] + n[i] * np.asarray(d)[:, None])
    lanes, conns, joints = [], [], []

    def lane(i, d, index, of, to, count=2, line=None):
        lanes.append({"id": len(lanes), "kind": "road", "road": 0, "from": of, "to": to, "index": index, "n": count, "sib": [], "width": V.LANE,
                      "speed": SPEED, "pts": r3(line) if line is not None else pts(i, d), "links": [], "signal": None})
        return lanes[-1]

    def joint(i, arms):
        joints.append({"id": len(joints), "pos": [round(float(v), 2) for v in p[i]], "radius": 8.0, "arms": arms, "signalized": False, "phases": 0,
                       "green": 8.0, "yellow": 2.5, "allred": 1.5, "offset": 0.0})
        return len(joints) - 1

    def conn(a, b, i, d, line=None):
        conns.append({"from": a["id"], "to": b["id"], "junction": a["to"], "turn": "straight", "speed": SPEED, "pts": r3(line) if line is not None else pts(i, d), "yields": [], "wait": None})
        return conns[-1]

    def pair(*q):
        """Lanes side by side, from left to right: one changes between neighbours."""
        for a, b in zip(q, q[1:]):
            for x, y in ((a, b), (b, a)):
                m = float(arc(np.array(x["pts"]))[-1])
                x["sib"].append(y["id"])
                x["links"].append([y["id"], 0.0, round(m, 3), 0.0, None])
    h = V.LANE / 2
    end = len(p) - 1
    E, W, J = (R["sides"][k] for k in "EWJ")

    def over_to(a, b, x):
        """From the line a (points a metre) into the line b, both as long: x the share of b along them."""
        return a * (1 - x[:, None]) + b * x[:, None]
    # where the entrance joins: its lane runs beside ours up to JOIN - 60, then over into it. Where the one from the east joins: the same on the right
    a, b = 2050 - S0, 2110 - S0
    a1, b1 = -254 - S0, -149 - S0      # where the ramp leaves the 湾岸線
    a2, b2 = MERGE2[0] - S0, MERGE2[1] - S0
    ends = [joint(0, 1), joint((a + b) // 2, 3), joint(end, 1), joint(RAMP_S[0] - S0, 1), joint(OTHER_S[1] - S0, 1), joint(OTHER_S[0] - S0, 1),
            joint((a1 + b1) // 2, 3), joint((a2 + b2) // 2, 3)]
    ours_ = lambda u, v, of, to: [lane(np.arange(u, v + 1), np.full(v + 1 - u, k * h), q, of, to) for q, k in ((0, 1), (1, -1))]
    first = ours_(b2, a, ends[7], ends[1])
    then = ours_(b, end, ends[1], ends[2])
    up = ours_(b1, a2, ends[6], ends[7])
    pair(*first)
    pair(*then)
    pair(*up)
    i = np.arange(a, b + 1)
    ours = [conn(x, y, i, np.full(len(i), k * h)) for x, y, k in zip(first, then, (1, -1))]
    r = lambda i: np.interp(i + S0, np.arange(RAMP_S[0], RAMP_S[1] + 1, STEP), R["rel"])
    i = np.arange(RAMP_S[0] - S0, a + 1)
    ramp = lane(i, r(i), 0, ends[3], ends[1], 1)
    i = np.arange(a, b + 1)
    d = h + (r(np.array([a]))[0] - h) * (1 - step3(a, b - 6, i))
    over = conn(ramp, then[0], i, d)
    m = int(np.argmax(d - h < 2.5))
    over["yields"] = [[conns.index(ours[0]), round(float(b - a), 3), round(float(b - a), 3)]]
    over["wait"] = round(max(0.0, m - 1.0), 3)
    i = np.arange(OTHER_S[1] - S0 - 2, OTHER_S[0] - S0 + 1, -1)
    away = [lane(i, R["od"][i] + k * h, q, ends[4], ends[5]) for q, k in ((0, -1), (1, 1))]
    pair(*away)
    # ------------------------------------------------------------------ the trench: three lanes, then five
    i = np.arange(0, a1 + 1)
    trunk = [lane(i, np.full(len(i), d), q, ends[0], ends[6], 3) for q, d in enumerate((h, -h, -3 * h))]
    pair(*trunk)
    off = lambda q, d: offset(q, np.full(len(q), d))
    gate = [joint(0, 1), joint(0, 1), joint(0, 1), joint(0, 3)]
    for g, q in zip(gate, (E["p"][-1], W["p"][-1], W["p"][0], W["p"][80])):
        joints[g]["pos"] = r3([q])[0]
    # the lanes of the 湾岸線 from where they are apart from ours (b1) to the end: in our frame as far as the nose, then along its own line
    k = np.arange(b1, NOSE - S0 + 1)
    far = []
    for q, (d0, d1) in enumerate(((h, 2 * h), (-h, 0.0), (-3 * h, -2 * h))):
        near_ = p[k] + n[k] * (R["eo"][k] + d0)[:, None]
        line = np.concatenate([near_[:-10], off(E["p"], d1)[10:]])
        line = whittaker(resample(line, 1.0), np.ones(len(resample(line, 1.0))), 3e3)
        far.append(lane(None, None, q, ends[6], gate[0], 3, line))
    pair(*far)
    i = np.arange(a1, b1 + 1)
    x = step3(0, len(i) - 1, np.arange(len(i)))
    out = [conn(trunk[0], up[0], i, np.full(len(i), h)), conn(trunk[1], up[1], i, np.full(len(i), -h))]
    for q, (of, d0, d1) in enumerate(((1, -h, h), (1, -h, -h), (2, -3 * h, -3 * h))):
        out.append(conn(trunk[of], far[q], i, d0 * (1 - x) + (R["eo"][i] + d1) * x))
    # the other way: three lanes; the left one also goes over to the ramp towards ours
    c = SIDES["W"]["before"] + SIDES["J"]["from"] - 62
    w0 = [lane(None, None, q, gate[2], gate[3], 3, off(W["p"], d)[:c + 1]) for q, d in enumerate((2 * h, 0.0, -2 * h))]
    w1 = [lane(None, None, q, gate[3], gate[1], 3, off(W["p"], d)[c + 60:]) for q, d in enumerate((2 * h, 0.0, -2 * h))]
    pair(*w0)
    pair(*w1)
    for u, v, d in zip(w0, w1, (2 * h, 0.0, -2 * h)):
        conn(u, v, None, None, off(W["p"], d)[c:c + 61])
    # the ramp from the east: its own line, then beside ours, then over into our right lane
    i = np.arange(NOSE2 - S0, a2 + 1)
    mine = p[i] + n[i] * R["jo"][i][:, None]
    line = np.concatenate([J["p"][:-12], mine[6:]])
    line = whittaker(resample(line, 1.0), np.ones(len(resample(line, 1.0))), 3e3)
    east = lane(None, None, 0, gate[3], ends[7], 1, line)
    x = step3(0, 60, np.arange(61))
    conn(w0[0], east, None, None, resample(W["p"][c:c + 61] + normals(W["p"])[c:c + 61] * (2 * h * (1 - x) + float(project(W["p"], line[:1])[1][0]) * x)[:, None], 1.0))
    i = np.arange(a2, b2 + 1)
    first_ = [conn(x_, y, i, np.full(len(i), k * h)) for x_, y, k in zip(up, first, (1, -1))]
    d = -h + (R["jo"][a2] + h) * (1 - step3(a2, b2 - 6, i))
    over = conn(east, first[1], i, d)
    m = int(np.argmax(-h - d < 2.5))
    over["yields"] = [[conns.index(first_[1]), round(float(b2 - a2), 3), round(float(b2 - a2), 3)]]
    over["wait"] = round(max(0.0, m - 1.0), 3)
    return lanes, conns, joints, {"ours": [[trunk[0]["id"], 0, a1], [up[0]["id"], b1, a2], [first[0]["id"], b2, a], [then[0]["id"], b, end]], "ramp": ramp["id"],
                                  "gates": {**{t["id"]: 3 for t in trunk}, ramp["id"]: 1, **{t["id"]: 3 for t in away}, **{t["id"]: 3 for t in w0}}}


# ---------------------------------------------------------------------- the .bin
class Pack:
    """Named arrays behind a JSON line; every column holds differences, which gzip likes."""

    def __init__(self):
        self.head, self.body = {}, b""

    def add(self, name, a, q=1.0, off=(0,), kind="i2", diff=True):
        a = np.atleast_2d(np.asarray(a, float))
        v = np.round((a - np.asarray(off, float)) / q).astype(np.int64)
        assert np.abs(v).max() < {"i2": 32768, "u1": 256, "i4": 2 ** 31}[kind], (name, np.abs(v).max())
        self.head[name] = {"n": int(v.shape[0]), "k": int(v.shape[1]), "q": q, "off": [float(x) for x in off], "t": kind, "d": int(diff)}
        if diff:
            v = np.diff(v, axis=0, prepend=0)
        self.body += v.T.astype("<" + kind).tobytes()
        self.body += b"\0" * (-len(self.body) % 4)

    def done(self):
        line = json.dumps(self.head).encode()
        line += b" " * (-(len(line) + 1) % 4) + b"\n"
        return gzip.compress(line + self.body, 9, mtime=0)


def indexed(tri, q):
    """Triangles as points and indices, the points sorted so that neighbours stand together."""
    v = np.round(tri.reshape(-1, 3) / q).astype(np.int64)
    u, inv = np.unique(v, axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    ok = (inv[:, 0] != inv[:, 1]) & (inv[:, 1] != inv[:, 2]) & (inv[:, 0] != inv[:, 2])
    inv = inv[ok]
    inv = inv[np.argsort(inv.min(1), kind="stable")]
    return u * q, inv


def structures(tri, R):
    """What the model has besides the decks that are built anew: piers, ramps, the lower deck of the approaches, the loop, the other lines."""
    p, z = R["p"], R["zi"]
    n = normals(p)
    c = tri.mean(1)
    lo, hi = tri[..., 2].min(1), tri[..., 2].max(1)
    keep = (tri[..., :2].min(1) > np.array(BOX[:2])).all(1) & (tri[..., :2].max(1) < np.array(BOX[2:]) - [8, 0]).all(1)
    i, best = np.zeros(len(c), int), np.full(len(c), 1e18)
    for k in range(0, len(p), 4):
        d2 = ((c[:, :2] - p[k]) ** 2).sum(1)
        m = d2 < best
        best[m], i[m] = d2[m], k
    d = ((c[:, :2] - p[i]) * n[i]).sum(1)
    s = i + S0
    away = np.sqrt(best)
    inside = away < np.abs(d) + 4
    top = z[i]
    ours = inside & (d < R["left"][i] + 1.3) & (d > -R["right"][i] - 1.3) & (lo > top - 3.4) & (hi < top + 5)
    j = np.clip(i - (OTHER_S[0] - S0), 0, OTHER_S[1] - OTHER_S[0]) / STEP
    oz = np.interp(j, np.arange(len(R["oz"])), R["oz"])
    there = (s > OTHER_S[0]) & (s < OTHER_S[1])
    out = np.where((s > 1880) & (s < 2140), np.interp(s, [1880, 1886, 1980, 2060, 2140], [5, 11, 9.4, 8.2, 5]), 5.4)
    theirs = inside & there & (d < R["od"][i] + 5.4) & (d > R["od"][i] - out - 0.9) & (lo > oz - 3.4) & (hi < oz + 5)
    between = inside & there & (R["od"][i] > -14) & (d < 0) & (d > R["od"][i]) & (lo > np.minimum(oz, top) - 3.4) & (hi < top + 5)
    ramp = inside & (s > RAMP_S[0] + 8) & (s < RAMP_S[1])
    r = np.interp(s, np.arange(RAMP_S[0], RAMP_S[1] + 1, STEP), R["rel"])
    rz = np.interp(s, np.arange(RAMP_S[0], RAMP_S[1] + 1, STEP), R["rz"])
    ramp &= (np.abs(d - r) < 4.2) & (lo > rz - 3.0) & (hi < rz + 4)
    # the hanging part: everything over the water between the anchorages but the feet of the towers
    hung = inside & (s > BRIDGE[0] + 16) & (s < BRIDGE[1] - 12) & (np.abs(d + 6.5) < 24) & (hi > 9)
    # where our deck ends in the model, and what is left of cables and hangers over the anchorages
    over = inside & (s > BRIDGE[0] - 60) & (s < BRIDGE[1] + 60) & (np.abs(d + 6.5) < 22) & (hi > top + 1.2) & (np.linalg.norm(np.ptp(tri, axis=1), axis=1) < 3.0)
    # and whatever else of the model reaches over the asphalt
    def reaches(q):
        k = np.zeros(len(q), int)
        far = np.full(len(q), 1e18)
        for m in range(0, len(p), 4):
            d2 = ((q[:, :2] - p[m]) ** 2).sum(1)
            near = d2 < far
            far[near], k[near] = d2[near], m
        e = ((q[:, :2] - p[k]) * n[k]).sum(1)
        way = (k + S0 > OTHER_S[0]) & (k + S0 < OTHER_S[1])
        a, b = z[k] - 0.5, z[k] + 5.2
        return (np.sqrt(far) < np.abs(e) + 2) & (q[:, 2] > a) & (q[:, 2] < b) & (((e < R["left"][k]) & (e > -R["right"][k])) | (way & (e < R["od"][k] + 4.2) & (e > R["od"][k] - np.where((k > V.ZEBRA[0] - S0) & (k < 2130 - S0), R["left"][k], 4.2))))
    mine = np.flatnonzero(keep & (away < 60))
    t3 = tri[mine]
    hit = np.zeros(len(mine), bool)
    for u, v in [(i / 5, j / 5) for i in range(6) for j in range(6 - i)]:
        hit |= reaches(t3[:, 0] + (t3[:, 1] - t3[:, 0]) * u + (t3[:, 2] - t3[:, 0]) * v)
    across = np.zeros(len(tri), bool)
    across[mine[hit]] = True
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    small = (area < 0.12) & (away > 60) | (area < 0.6) & (away > 350)
    # the decks of the junction's other roads
    others = np.zeros(len(tri), bool)
    pier = (hi - lo > 3.5) & (np.ptp(tri[..., :2], axis=1).max(1) < 3.0)
    for name, q in R["sides"].items():
        m = normals(q["p"])
        i, best = np.zeros(len(c), int), np.full(len(c), 1e18)
        for k in range(0, len(q["p"]), 4):
            d2 = ((c[:, :2] - q["p"][k]) ** 2).sum(1)
            near = d2 < best
            best[near], i[near] = d2[near], k
        d = ((c[:, :2] - q["p"][i]) * m[i]).sum(1)
        t = [np.interp(i, q["at"], q[k]) for k in ("z", "l", "r", "fill")[:4 if "fill" in q else 3]]
        gap = t[3] + 0.8 if len(t) > 3 else 0.0
        on = (np.sqrt(best) < np.abs(d) + 4) & (d < t[1] + np.where((name == "J") & (i < 60), 5.0, 1.6)) & (d > -t[2] - 1.6 - gap)
        on &= ~(pier & (d < -t[2] - 0.4) & (d > -t[2] - 2.6))      # (what stands between the two ways may stay)
        others |= on & (lo > t[0] - 3.4) & (hi < t[0] + 5.5)
    keep &= ~(ours | theirs | between | ramp | hung | over | small | across | others)
    return tri[keep], {k: int(v.sum()) for k, v in dict(ours=ours, theirs=theirs | between, ramp=ramp, hung=hung, over=over, across=across, others=others, small=small).items()}


def joined(a, n):
    """Group numbers of n things, a: rows of things that belong together."""
    root = np.arange(n)

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for r in a:
        k = find(r[0])
        for q in r[1:]:
            root[find(q)] = k
    return np.array([find(i) for i in range(n)])


def bodies(tris):
    """The triangles of one high house without its masts and guy wires (rods: long, and thin both ways) and without what hangs in
    the air when they are gone."""
    t = np.array(tris)
    v, inv = np.unique(np.round(t.reshape(-1, 3), 1), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    body = joined(inv, len(v))[inv[:, 0]]
    good = np.ones(len(t), bool)
    for k in np.unique(body):
        q = v[np.unique(inv[body == k])]
        size = np.ptp((q - q.mean(0)) @ np.linalg.svd(q - q.mean(0), full_matrices=False)[2].T, axis=0)
        if len(size) == 3 and size[0] > 6 and size[1] < 1.6 and size[2] > 0.08:      # (a flat strip is a piece of a wall)
            good[body == k] = False
    t = t[good]
    if not len(t):
        return []
    # what touches what: the triangles leave their mark in cells of 1 m
    own, cell = [], []
    count = np.ceil(np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2).max(1) / 0.7).astype(int)
    for n in np.unique(count):
        i = np.flatnonzero(count == n)
        a, b = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        a, b = a[a + b <= n] / n, b[a + b <= n] / n
        c = np.floor((t[i, 0, None] + (t[i, 1] - t[i, 0])[:, None] * a[:, None] + (t[i, 2] - t[i, 0])[:, None] * b[:, None]) * 2).astype(int)
        q = np.unique(np.c_[np.repeat(i, len(a)), c.reshape(-1, 3)], axis=0)      # half metres, once each
        own.append(q[:, 0])
        cell.append(q[:, 1:] / 2 + 0.25)
    own, cell = np.concatenate(own), np.concatenate(cell)
    links = []
    for shift in (0.0, 0.5):
        _, c = np.unique(np.floor(cell + shift).astype(int), axis=0, return_inverse=True)
        links.append(np.unique(np.c_[own, c.ravel() + len(t)], axis=0))
        group = joined(links[-1], len(t) + c.max() + 1)[:len(t)]
        links[-1] = np.c_[np.arange(len(t)), group]
    group = joined(np.r_[links[0], links[1]], len(t))
    base = t[..., 2].min()
    low = {k for k in np.unique(group) if t[group == k][..., 2].min() < base + 6}
    return list(t[np.isin(group, list(low))])


def houses(feats):
    """(outlines with heights of the common houses, triangles of the high ones)."""
    out, high = [], []
    for h, q in feats:
        one = [r for l, hole, r in q if l == 1 and not hole]
        two = [t for l, hole, r in q if l == 2 and not hole for t in ears(r)]
        c = np.concatenate([r for _, _, r in q]).mean(0)
        if not (BOX[0] < c[0] < BOX[2] and BOX[1] < c[1] < BOX[3]):
            continue
        z = np.concatenate([r[:, 2] for _, _, r in q])
        z0, z1 = float(z.min()), float(z.max())
        if z1 - z0 < 3.2:
            continue
        if two and z1 - z0 > 60:      # one roof runs from the ground up to 121 m, a slope of 50 degrees: a fault of the model, by the look of it. A block instead
            a = np.array(two)
            n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
            w = np.linalg.norm(n, axis=1)
            if w[(np.abs(n[:, 2]) > 0.25 * w) & (np.abs(n[:, 2]) < 0.93 * w) & (np.ptp(a[..., 2], axis=1) > 30)].sum() / 2 > 2000:
                two, h, z1 = [], 25.0, z0 + 25
        if two and z1 - z0 > 38 and len(two) < 9000:
            high += bodies(two)
            continue
        # the outline: the ground of the model
        flat = [r for r in one if np.ptp(r[:, 2]) < 0.05] or [t for t in (np.array(two) if two else []) if np.ptp(t[:, 2]) < 0.05 and t[:, 2].mean() < z0 + 0.6]
        if not flat:
            continue
        lo = np.min([r[:, 2].mean() for r in flat])
        flat = [r for r in flat if r[:, 2].mean() < lo + 0.3]
        x0, y0 = np.min([r[:, :2].min(0) for r in flat], axis=0) - 2
        x1, y1 = np.max([r[:, :2].max(0) for r in flat], axis=0) + 2
        k = 4.0
        im = np.zeros((int((y1 - y0) * k) + 1, int((x1 - x0) * k) + 1), np.uint8)
        for r in flat:
            cv2.fillPoly(im, [np.int32(np.round((r[:, :2] - [x0, y0]) * k))], 255)
        im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for g in cv2.findContours(im, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            g = cv2.approxPolyDP(g, 3.0, True)[:, 0]
            if len(g) < 3 or cv2.contourArea(np.int32(g)) < 24 * k * k:
                continue
            ring = g / k + [x0, y0]
            if np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]) < 0:
                ring = ring[::-1]
            out.append((min(z1, z0 + h) if 0 < h < 900 else z1, ring))
    return out, np.array(high)


def ground(wtr, tran, osm):
    """The shore as rings (m), what covers the ground (2 m cells: 0 water, 1 paved, 2 street, 3 green, 4 sand, 5 trees), and water or land
    far round it (40 m cells)."""
    x0, y0, x1, y1 = BOX
    w, h = int(x1 - x0), int(y1 - y0)
    P = lambda r, k=1.0: np.int32(np.round(np.column_stack([(r[:, 0] - x0) * k, (y1 - r[:, 1]) * k]) * 8))
    sea = np.zeros((h, w), np.uint8)
    for _, q in wtr:
        for l, hole, r in q:
            if l == 1 and not hole:
                cv2.fillPoly(sea, [P(r)], 1, shift=3)
    sea = cv2.morphologyEx(sea, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - sea, connectivity=4)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 400:
            sea[lab == i] = 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(sea, connectivity=4)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 900:
            sea[lab == i] = 0
    k = 0.5
    cover = np.ones((h // 2, w // 2), np.uint8)
    node = {e["id"]: ((e["lon"] - ORG[1]) * KX, (e["lat"] - ORG[0]) * KY) for e in osm if e["type"] == "node"}
    green = {"park": 3, "garden": 3, "grass": 3, "grassland": 3, "recreation_ground": 3, "wood": 5, "forest": 5, "scrub": 5, "beach": 4, "sand": 4}
    order = []
    for e in osm:
        if e["type"] != "way" or len(e["nodes"]) < 4 or e["nodes"][0] != e["nodes"][-1]:
            continue
        t = e.get("tags", {})
        c = green.get(t.get("leisure")) or green.get(t.get("landuse")) or green.get(t.get("natural"))
        if c:
            r = np.array([node[i] for i in e["nodes"] if i in node])
            order.append((-abs(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])), c, r))
    for _, c, r in sorted(order, key=lambda o: o[0]):
        cv2.fillPoly(cover, [P(r, k)], c, shift=3)
    for _, q in tran:
        for l, hole, r in q:
            if l == 1 and not hole:
                cv2.fillPoly(cover, [P(r, k)], 2, shift=3)
    # the two old forts in the bay are wooded, whatever the map says about their paths
    n, lab, st, mid = cv2.connectedComponentsWithStats(1 - sea, connectivity=4)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 60000 and mid[i][0] < w - 100:
            m = cv2.resize((lab == i).astype(np.uint8), (cover.shape[1], cover.shape[0]), interpolation=cv2.INTER_NEAREST)
            cover[cv2.erode(m, np.ones((5, 5), np.uint8)) > 0] = 5
    small = cv2.resize(sea, (cover.shape[1], cover.shape[0]), interpolation=cv2.INTER_NEAREST)
    cover[small > 0] = 0
    pad = 3000
    wide = cv2.copyMakeBorder(1 - sea, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    rings = []
    cs, tree = cv2.findContours(wide, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for c, t in zip(cs, tree[0]):
        c = cv2.approxPolyDP(c, 1.2, True)[:, 0]
        if len(c) > 2:
            rings.append((int(t[3] >= 0), np.column_stack([c[:, 0] + x0 - pad + 0.5, y1 + pad - c[:, 1] - 0.5])))
    far = cv2.resize(wide, (wide.shape[1] // 40, wide.shape[0] // 40), interpolation=cv2.INTER_AREA)
    return rings, cover, far, pad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "plateau"), help="where the files of the 3D city model are")
    ap.add_argument("--memo", help="keep what was read from them here, for the next time")
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "towns"))
    args = ap.parse_args()
    with open(os.path.join(ROOT, "data", "osm", "osm_rainbow.json")) as f:
        osm = json.load(f)["elements"]
    brid = triangles(read(args.cache, "brid", args.memo), 2)
    R = road(osm, Surface(brid))
    lanes, conns, joints, where = lanes_of(R)
    p, s = R["p"], R["s"]
    at = np.arange(0, len(p), STEP)
    r2 = lambda a: [round(float(v), 2) for v in a]
    r3 = lambda a: [round(float(v), 3) for v in a]
    # the axis of the bridge: a straight line through its middle, half way between the two ways
    k = np.arange(int(BRIDGE[0]) + 30 - S0, int(BRIDGE[1]) - 20 - S0)
    m = p[k] + normals(p)[k] * (R["od"][k] / 2)[:, None]
    c = m.mean(0)
    u = np.linalg.svd(m - c)[2][0]
    u = u * np.sign((m[-1] - m[0]) @ u)
    rest = np.concatenate([p] + [q["p"] for q in R["sides"].values()])
    lo, hi = rest.min(0) - 60, rest.max(0) + 60
    hw = V.LANE + V.SHOULDER[0]
    own = lambda q: [round(x - S0, 1) for x in q]
    town = {
        "format": "keisim-town", "version": 1, "seed": 1107, "style": "rainbow", "name": f"rainbow_{VERSION}",
        "credit": "© OpenStreetMap contributors (ODbL 1.0); 国土交通省 PLATEAU（CC BY 4.0）を加工して作成",
        "origin": [0.0, 0.0], "bbox": [round(float(v), 1) for v in (*lo, *hi)],
        "cfg": {"lane_width": V.LANE, "shoulder": V.SHOULDER[0], "sidewalk_width": 0.0, "road_half_width": hw, "walk_outer": hw,
                "left_hand_traffic": True, "speed_limit": SPEED, "signal_mode": "two_phase", "stop_line_setback": 5.0},
        "roads": [{"id": 0, "a": 0, "b": 1, "length": float(len(p) - 1), "kind": "main", "lane_width": V.LANE, "shoulder": V.SHOULDER[0], "sidewalk": 0.0,
                   "half_width": hw, "walk_outer": hw, "speed_limit": SPEED, "center_line": "dashed", "edge_line": "lane", "oneway": True,
                   "center": [r3(q) for q in p]}],
        "junctions": joints, "signals": [], "buildings": [], "trees": [], "parcels": [], "far_town": False,
        "lane_graph": {"lanes": lanes, "conns": conns},
        "bay": {"step": STEP, "z": r3(R["z"]), "left": r2(R["left"][at]), "right": r2(R["right"][at]), "od": r2(R["od"][at]),
                "other": own(OTHER_S), "oz": r3(R["oz"]), "ramp": own(RAMP_S), "rd": r2(R["rel"]), "rz": r3(R["rz"]),
                "start": START - S0, "finish": FINISH - S0, "bridge": own(BRIDGE), "lanes": where["ours"], "entrance": where["ramp"], "gates": where["gates"],
                "s0": S0, "wcut": SIDES["W"]["before"], "ahead": [[a - S0, b] for a, b in V.AHEAD], "mouth": MOUTH - S0, "nose": NOSE - S0, "nose2": NOSE2 - S0, "merge2": own(MERGE2), "eo": r2(R["eo"][at[at <= NOSE - S0]]),
                "jo": r2(R["jo"][np.arange(NOSE2 - S0, 830 - S0, STEP)]), "fill": r2(R["fill"]), "hole": [r2(q) for q in R["hole"]],
                "sides": [{"name": k, "lanes": q["lanes"], "center": [r3(v) for v in q["p"]], "z": r3(q["z"]), "l": r2(q["l"]), "r": r2(q["r"]),
                           **({"fill": r2(q["fill"])} if "fill" in q else {})} for k, q in R["sides"].items()],
                "axis": [round(float(v), 5) for v in (*c, *u)],
                "zebra": own(V.ZEBRA), "merge": own(V.MERGE), "fences": [own(q) for q in V.FENCES], "joint": V.JOINT - S0,
                "gantries": [[a - S0, b, c_] for a, b, c_ in V.GANTRIES], "signs": [[a - S0, b] for a, b in V.SIGNS], "lamps": list(V.LAMPS),
                "wall": [V.WALL, V.WALL_H], "fence": list(V.FENCE), "dash": list(V.DASH), "mdash": list(V.MERGE_DASH)},
    }
    path = os.path.join(args.out, f"town_rainbow_{VERSION}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(town, f, ensure_ascii=False, separators=(",", ":"))
    kit = Pack()
    off = (400.0, 100.0, 0.0)
    rest, gone = structures(brid, R)
    v, i = indexed(rest, 0.05)
    kit.add("structP", v, 0.05, off)
    kit.add("structI", i, kind="i4")
    homes, high = houses(read(args.cache, "bldg", args.memo))
    v2, i2 = indexed(high, 0.1)
    kit.add("highP", v2, 0.1, off)
    kit.add("highI", i2, kind="i4")
    kit.add("homeN", [[len(r)] for _, r in homes], diff=False)
    kit.add("homeH", [[h] for h, _ in homes], 0.1, diff=False)
    kit.add("homeP", np.concatenate([r for _, r in homes]), 0.1, off[:2])
    rings, cover, far, pad = ground(read(args.cache, "wtr", args.memo), read(args.cache, "tran", args.memo), osm)
    kit.add("shoreN", [[len(r), h] for h, r in rings], diff=False)
    kit.add("shoreP", np.concatenate([r for _, r in rings]), 0.5, off[:2])
    kit.head["cover"] = {"w": cover.shape[1], "h": cover.shape[0], "x0": BOX[0], "y1": BOX[3], "cell": 2}
    kit.head["far"] = {"w": far.shape[1], "h": far.shape[0], "x0": BOX[0] - pad, "y1": BOX[3] + pad, "cell": 40}
    kit.add("coverV", cover.reshape(-1, 1), kind="u1", diff=False)
    kit.add("farV", far.reshape(-1, 1), kind="u1", diff=False)
    blob = kit.done()
    with open(os.path.join(args.out, f"rainbow_{VERSION}.bin"), "wb") as f:
        f.write(blob)
    zi = R["zi"]
    g = np.gradient(zi) * 100
    th = np.unwrap(np.arctan2(*np.gradient(p, axis=0).T[::-1]))
    kap = np.abs(np.convolve(np.gradient(th), np.ones(9) / 9, "same"))[10:-10]
    raw, w = R["raw"]
    print(f"road {len(p) - 1} m, driven {FINISH - START} m, height {zi.min():.1f}..{zi.max():.1f} m, grade {g.min():.1f}..{g.max():.1f} %, tightest bend {1 / kap.max():.0f} m")
    print(f"height read at {w.sum():.0f} of {len(w)} places, smoothed by {np.abs(R['z'] - raw)[w > 0].max():.2f} m at most; other way {R['ow'].sum():.0f} of {len(R['ow'])}, ramp {R['rw'].sum():.0f} of {len(R['rw'])}")
    print(f"line moved from the map by {R['mid'].min():.1f}..{R['mid'].max():.1f} m; left {R['left'].min():.2f}..{R['left'].max():.2f}, right {R['right'].min():.2f}..{R['right'].max():.2f}, other {R['od'].min():.1f}..{R['od'].max():.1f}")
    print(f"structures {len(i)} triangles of {len(brid)} (left out: {gone}), high houses {len(i2)}, houses {len(homes)}, shore {len(rings)} rings; axis {np.degrees(np.arctan2(u[0], u[1])) % 360:.1f} deg")
    print(f"{path}: {os.path.getsize(path) / 1e6:.2f} MB, .bin {len(blob) / 1e6:.2f} MB")
    return R


if __name__ == "__main__":
    main()
