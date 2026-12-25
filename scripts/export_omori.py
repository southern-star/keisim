#!/usr/bin/env python3
"""大森駅前 (Omori, Tokyo): the streets round one block beside the station for KeiSim Next (web/next, ?place=omori), built from a
driving video.

    uv run scripts/export_omori.py            # -> web/towns/town_omori_v1.json

Where the streets run, which way they go and the outlines of the houses are OpenStreetMap's (data/osm/osm_omori.json). How wide
the street is, how high the houses are, what their ground floors look like and what stands beside the road was measured in the
video (scripts/omori_survey.py); no picture of it is used. What the video does not show (the houses behind the first row, the
far side of the railway) is made up from the outline of the house.

The JSON is a keisim-town (lanes, signals, paint) with its own surfaces, and under "omori" the houses, the things along the
street, the lots, the railway and the bare land between them.
Map data (c) OpenStreetMap contributors, ODbL 1.0.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from keisim.realworld import town_config  # noqa: E402
from keisim.roadnet import TOMARE, Raster, RoadSpec, Town  # noqa: E402
from scripts import omori_survey as V  # noqa: E402
from scripts.export_town import export_town, r2, trace_shapes  # noqa: E402

VERSION, SEED = "v1", 8105
ORIGIN = (35.5885, 139.7280)          # latitude, longitude of the plan's (0, 0)
BOX = (-40.0, -110.0, 350.0, 480.0)   # west, south, east, north [m]: what is drawn in full
FAR = 170.0                           # m round it: plain houses
RES, KMH = 0.1, 1 / 3.6
STREET, S0 = 126905217, (271.9, 457.6)      # the street beside the station and the node its way is counted from


def xy(lat, lon):
    p = math.radians(ORIGIN[0])
    return ((lon - ORIGIN[1]) * math.pi / 180 * 6378137 * math.cos(p) * 1.00113, (lat - ORIGIN[0]) * math.pi / 180 * 6378137 * 0.99557)


class Map:
    def __init__(self, path):
        with open(path) as f:
            els = json.load(f)["elements"]
        self.n = {e["id"]: np.array(xy(e["lat"], e["lon"])) for e in els if e["type"] == "node"}
        self.tag = {e["id"]: e["tags"] for e in els if e["type"] == "node" and "tags" in e}
        self.w = {e["id"]: e for e in els if e["type"] == "way"}

    def line(self, i):
        return np.array([self.n[k] for k in self.w[i]["nodes"] if k in self.n])


class Line:
    """A polyline with places on it: at(s, d) is d to the left of it."""

    def __init__(self, p):
        self.p = np.asarray(p, float)
        self.s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(self.p, axis=0).T))])

    def th(self, s, r=2.5):
        a, b = self.raw(s - r), self.raw(s + r)
        return math.atan2(b[1] - a[1], b[0] - a[0])

    def raw(self, s):
        if s < 0 or s > self.s[-1]:
            a, b = (self.p[0], self.p[1]) if s < 0 else (self.p[-2], self.p[-1])
            u = (b - a) / math.hypot(*(b - a))
            return self.p[0] + u * s if s < 0 else self.p[-1] + u * (s - self.s[-1])
        return np.array([np.interp(s, self.s, self.p[:, 0]), np.interp(s, self.s, self.p[:, 1])])

    def at(self, s, d=0.0):
        t = self.th(s)
        return self.raw(s) + d * np.array([-math.sin(t), math.cos(t)])


def table(t, s):
    return float(np.interp(s, [a for a, _ in t], [b for _, b in t]))


class Mask:
    """A plan of the box in pixels of RES, row 0 at the north."""

    def __init__(self, pad=30.0):
        self.x0, self.y1 = BOX[0] - pad, BOX[3] + pad
        self.W, self.H = int((BOX[2] - BOX[0] + 2 * pad) / RES), int((BOX[3] - BOX[1] + 2 * pad) / RES)
        self.a = np.zeros((self.H, self.W), np.uint8)

    def px(self, p):
        p = np.asarray(p, float)
        return np.round(np.stack([(p[:, 0] - self.x0) / RES - 0.5, (self.y1 - p[:, 1]) / RES - 0.5], 1) * 16).astype(np.int32)

    def fill(self, ring, v=1):
        cv2.fillPoly(self.a, [self.px(ring)], v, cv2.LINE_8, 4)
        return self

    def strip(self, p, w, v=1):
        """A band w wide along a polyline, with round joints."""
        q = self.px(p)
        for a, b in zip(q, q[1:]):
            cv2.line(self.a, tuple(int(x) for x in a), tuple(int(x) for x in b), v, max(1, round(w / RES)), cv2.LINE_8, 4)
        return self

    def grow(self, m):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(m / RES) + 1,) * 2)
        o = Mask.__new__(Mask)
        o.__dict__ = {**self.__dict__, "a": cv2.dilate(self.a, k)}
        return o


# ---------------------------------------------------------------------- the network
def ways(m):
    """The streets that cars drive on: name -> (from, to, points, cross-section), and the places of their junctions."""
    st = Line([p for p in m.line(STREET)][next(i for i, p in enumerate(m.line(STREET)) if math.dist(p, S0) < 0.3):])
    own = Line([st.at(s, table(V.LINE, s)) for s in np.arange(0, 481.3, 3.0)] + [m.line(STREET)[-1]])      # the car's line, counted like the street
    s_of = lambda p: float(own.s[0]) if p is None else min(np.arange(0, own.s[-1], 0.5), key=lambda s: math.dist(own.raw(s), p))  # noqa: E731
    cut = lambda a, b: np.array([own.raw(s) for s in np.concatenate([np.arange(a, b, 4.0), [b]])])  # noqa: E731
    main = np.concatenate([m.line(393529411), m.line(254080019)[1:]])
    side, cross = m.line(221860180), m.line(254080017)[::-1]
    J = {"n1": own.raw(s_of((217.4, 350.3))), "n2": own.raw(s_of((166.6, 236.4))), "n4": own.raw(s_of((115.7, 120.2))), "n5": m.line(STREET)[-1],
         "n6": main[0], "n7": m.line(393529411)[-1], "n9": side[-1], "n0": main[-1]}
    s1, s2, s4 = (s_of(J[k]) for k in ("n1", "n2", "n4"))
    on = Line(main)
    k = lambda p: min(np.arange(0, on.s[-1], 0.25), key=lambda s: math.dist(on.raw(s), p))  # noqa: E731
    span = lambda a, b: np.array([a, *[on.raw(s) for s in np.arange(k(a) + 6, k(b) - 5, 4.0)], b])  # noqa: E731
    J.update(a1=own.raw(s1 - 74), a5=m.line(1199357262)[0], a6=Line(np.concatenate([[main[0]], *(m.line(w)[::-1] for w in (1308035081, 1304769635, 1303466390, 1302723870))])).raw(74),
             a7=Line(m.line(92831658)).raw(66), a0=Line(m.line(1342276580)[::-1]).raw(62))
    south = np.concatenate([[J["a6"]], [p for w in (1303466390, 1304769635, 1308035081) for p in m.line(w)[1 if w != 1303466390 else 0:]]])
    street = lambda sh=0.6: RoadSpec("residential", 3.0, sh, 0.0, 30 * KMH, "none", "none", oneway=True)  # noqa: E731
    two, bay = RoadSpec("street", 3.2, 1.25, 3.2, 40 * KMH, "dashed", "lane"), RoadSpec("alley", 3.4, 0.9, 0.0, 20 * KMH, "none", "none", oneway=True)
    low = Line(np.concatenate([m.line(1199357262), m.line(1308048764)[1:], m.line(1199357261)[1:]]))
    R = [("street", "a1", "n1", cut(s1 - 74, s1), street()), ("street", "n1", "n2", cut(s1, s2), street()), ("street", "n2", "n4", cut(s2, s4), street()),
         ("street", "n4", "n5", np.concatenate([cut(s4, own.s[-1] - 1), [J["n5"]]]), street()),
         ("bay", "n5", "n6", m.line(222295641), bay), ("low", "a5", "n5", np.array([*low.p[:-1], J["n5"]]), bay),
         ("sakura", "a6", "n6", south, two), ("sakura", "n6", "n7", span(J["n6"], J["n7"]), two), ("sakura", "n7", "n9", span(J["n7"], J["n9"]), two), ("sakura", "n9", "n0", span(J["n9"], J["n0"]), two),
         ("link", "n0", "n1", np.array([*m.line(164878434)[:-1], J["n1"]]), RoadSpec("residential", 3.2, 0.7, 2.0, 30 * KMH, "none", "lane", oneway=True)),
         ("side", "n2", "n9", np.array([J["n2"], *side[1:]]), RoadSpec("alley", 3.0, 0.4, 0.0, 20 * KMH, "none", "none", oneway=True)),
         ("cross", "n4", "n7", np.array([J["n4"], *cross[1:]]), RoadSpec("alley", 2.75, 0.3, 0.0, 30 * KMH, "none", "none")),
         ("east", "n7", "a7", np.array([Line(m.line(92831658)).raw(s) for s in (0, 12, 24, 36, 48, 66)]), RoadSpec("residential", 3.2, 0.9, 2.0, 30 * KMH, "none", "lane", oneway=True)),
         ("north", "n0", "a0", np.array([Line(m.line(1342276580)[::-1]).raw(s) for s in np.linspace(0, 62, 12)]), two)]
    return J, R, own


def town_of(J, R):
    ids = {n: i for i, n in enumerate(J)}
    t = Town.from_graph(SEED, town_config(), [J[n] for n in J], [(ids[a], ids[b], p, sp) for _, a, b, p, sp in R], {ids["n0"], ids["n7"]}, [], name=f"omori_{VERSION}")
    t.max_vehicle_dims, t.extra_lots, t.trees = (6.0, 2.0), False, []
    return t


# ---------------------------------------------------------------------- the ground
ISLES = (((90.5, 17.0), (115.5, 5.2), 3.2), ((82, 9.6), (114.5, -6.2), 3.4), ((73, 0.2), (117.5, -21.3), 3.4), ((69, -10.5), (121.5, -36.5), 3.4), ((60, -28.5), (128, -62.5), 5.0))
WIDTH = {"secondary": (9.5, 3.0), "tertiary": (8.6, 3.0), "unclassified": (5.4, 1.6), "residential": (4.6, 0), "service": (3.6, 0)}
DRIVEN = {STREET, 222295641, 1199357262, 1308048764, 1199357261, 1308035081, 1304769635, 1303466390, 393529411, 254080019, 164878434, 221860180, 254080017}


def ground(m, town, own, solid):
    """What is asphalt and what is sidewalk."""
    road, walk = Mask(), Mask()
    for i, w in m.w.items():
        k = WIDTH.get(w["tags"].get("highway"))
        if k and i not in DRIVEN and w["tags"].get("tunnel") != "building_passage":
            road.strip(m.line(i), k[0])
            if k[1]:
                walk.strip(m.line(i), k[0] + 2 * k[1])
    for i, w in m.w.items():      # the paved squares of the map
        if w["tags"].get("highway") == "pedestrian" and w["tags"].get("area") == "yes":
            walk.fill(m.line(i))
    street = {rd.id for rd in town.roads if rd.spec.oneway and rd.spec.edge == "none" and rd.spec.lane_width == 3.0 and rd.spec.kind == "residential"}
    for rd in town.roads:
        if rd.id not in street:
            walk.fill(town.road_polygon(rd, rd.walk_outer))
            road.fill(town.road_polygon(rd, rd.half_width))
    for j in town.junctions:
        if len(j.arms) > 1:
            walk.fill(j.walk_poly)
            road.fill(j.road_poly)
    for p in town.conn_road_polys:
        road.fill(p)
    S = np.arange(0.0, own.s[-1] + 0.1, 1.0)
    L, R = [own.at(s, table(V.EDGE_L, s)) for s in S], [own.at(s, -table(V.EDGE_R, s)) for s in S]
    road.fill(np.array(L + R[::-1]))
    walk.fill(np.array([own.at(s, -table(V.EDGE_R, s) + 0.2) for s in S] + [own.at(s, -7.6 if s < 372 else -7.2) for s in S][::-1]))
    walk.fill(np.array([own.at(s, 2.8) for s in S if 436 < s < 473] + [own.at(s, 4.5) for s in S if 436 < s < 473][::-1]))      # the strip before the buses
    # the bus terminal: asphalt with islands along the rows of trees and roofs, and the pavement round it
    bus = m.line(92831661)
    road.fill(bus)
    # the pavement before the houses north of it: on the map part of the terminal, in the video out of sight
    g, front = Line(town.roads[4].center), Mask()
    front.fill(np.array([g.at(s, 3.3) for s in (-1.0, 12.0, 24.0, g.s[-1] + 2.0)] + [g.at(s, 16.0) for s in (g.s[-1] + 2.0, 24.0, 12.0, -1.0)]))
    keep = Mask()
    for p in [*town.conn_road_polys, *(town.road_polygon(rd, rd.half_width) for rd in town.roads if rd.id != 4)]:
        keep.fill(p)
    front.a &= bus_a(bus) & (1 - keep.a)
    road.a &= 1 - front.a
    walk.a |= front.a
    isle = Mask()
    for a, b, w in ISLES:
        isle.strip([a, b], w)
    solid2 = solid.grow(0.2)
    road.a &= (1 - isle.a) & (1 - solid2.a)
    walk.a = (walk.a | isle.a) & (1 - road.a) & (1 - solid.a)
    return road, walk


def bus_a(ring):
    q = Mask()
    q.fill(ring)
    return q.a


def paint(town, own, m):
    """What is painted on the street beside the station, from the video."""
    strip = lambda a, b, d, w: np.array([own.at(s, d + w / 2) for s in np.append(np.arange(a, b, 3.0), b)] + [own.at(s, d - w / 2) for s in np.append(np.arange(a, b, 3.0), b)][::-1])  # noqa: E731
    town.markings += [strip(a, b, d, 0.15) for a, b, d in V.LINES]
    for a, da, b, db in V.LEAD_IN:
        S = np.linspace(a, b, 5)
        town.markings.append(np.array([own.at(s, np.interp(s, (a, b), (da, db)) + 0.075) for s in S] + [own.at(s, np.interp(s, (a, b), (da, db)) - 0.075) for s in S][::-1]))
    for s in V.DIAMONDS:
        tip = [own.at(s + 2.5), own.at(s, 0.75), own.at(s - 2.5), own.at(s, -0.75)]
        for a, b in zip(tip, tip[1:] + tip[:1]):
            e = (b - a) / math.dist(a, b)
            q = np.array([-e[1], e[0]]) * 0.13
            town.markings.append(np.array([a - q, b - q, b + q, a + q]))
    town.markings.append(strip(V.STOP - 0.225, V.STOP + 0.225, 0.0, 3.1))
    for k, glyph in enumerate(TOMARE):                                # 止まれ before it, letters like roadnet's
        n, c, left = len(glyph), len(glyph[0]), 1.2 - k * 0.84
        for r, row in enumerate(glyph):
            for q in re.finditer("#+", row):
                e1, e0 = V.STOP - 1.0 - r * 2.6 / n, V.STOP - 1.0 - (r + 1) * 2.6 / n
                d0, d1 = left - q.start() * 0.72 / c, left - q.end() * 0.72 / c
                town.markings.append(np.array([own.at(e0, d0), own.at(e0, d1), own.at(e1, d1), own.at(e1, d0)]))
    a, b = V.ZEBRA
    for d in np.arange(-1.55, 3.0, 0.9):
        town.crosswalks.append(np.array([own.at(a, d - 0.225), own.at(a, d + 0.225), own.at(b, d + 0.225), own.at(b, d - 0.225)]))

    def zebra(p, th, w, long=3.4):      # stripes along th, side by side over the width w
        u, n = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        for d in np.arange(-w / 2 + 0.45, w / 2 - 0.2, 0.9):
            c = np.asarray(p) + n * d
            town.crosswalks.append(np.array([c - u * long / 2 - n * 0.225, c - u * long / 2 + n * 0.225, c + u * long / 2 + n * 0.225, c + u * long / 2 - n * 0.225]))
    c = m.line(254080017)[::-1]
    t = math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0])
    zebra(c[0] + 7.4 * np.array([math.cos(t), math.sin(t)]), t, 5.6)
    b = Line(m.line(222295641))
    zebra(b.at(12.5, -0.1), b.th(12.5), 6.6)
    zebra(own.raw(469.5), own.th(469.5), 5.2)
    zebra(m.line(1199357261)[0], math.atan2(14.4, 7.4), 6.4)
    # Along the terminal, out of sight in the video: the line that leads past the islands
    g = Line(town.roads[4].center)
    z = min(np.arange(0, g.s[-1], 0.25), key=lambda s: math.dist(g.raw(s), b.at(12.5)))
    for a, b in ((-2.0, z - 2.6), (z + 2.6, g.s[-1] + 1.0)):
        town.markings += [np.array([g.at(a, d + 0.075), g.at(b, d + 0.075), g.at(b, d - 0.075), g.at(a, d - 0.075)]) for d in (1.75, -1.75)]
    # the arrow to the left before the terminal
    t, p = own.th(463), own.raw(461.5)
    u, n = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    for q in ([(-2.2, -0.1), (0.4, -0.1), (0.4, 0.1), (-2.2, 0.1)], [(0.2, -0.1), (0.4, -0.1), (0.95, 0.55), (0.75, 0.68)], [(0.35, 0.35), (1.35, 0.42), (0.95, 1.25)]):
        town.markings.append(np.array([p + u * a + n * b for a, b in q]))


# ---------------------------------------------------------------------- the houses and the rest
def houses(m, own):
    out, solid = [], Mask()
    c0 = np.array([(BOX[0] + BOX[2]) / 2, (BOX[1] + BOX[3]) / 2])
    for i, w in sorted(m.w.items()):
        t = w["tags"]
        if "building" not in t or V.HOUSES.get(i, 0) is None:
            continue
        p = m.line(i)[:-1]
        q = np.abs(p.mean(0) - c0) - [(BOX[2] - BOX[0]) / 2, (BOX[3] - BOX[1]) / 2]
        if len(p) < 3 or max(q) > FAR:
            continue
        p = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), 0.12, True).reshape(-1, 2).astype(float)
        area = cv2.contourArea(p.astype(np.float32), True)
        p, area = (p[::-1], -area) if area < 0 else (p, area)      # the sides run counter-clockwise in the plan
        if area < 7 or int(t.get("layer", 0)) > 0 or t["building"] in ("roof", "train_station"):
            continue
        if V.HOUSES.get(i):
            p = np.array([clear(own, q) for q in p])
        r = np.random.default_rng(i % (1 << 31))
        near = max(q) < 0
        busy = near and (p[:, 0].max() > 30)                       # east of the railway: the town's middle
        lv = int(float(t["building:levels"])) if "building:levels" in t else None
        k = V.HOUSES.get(i)
        n = k["n"] if k else lv or int(1 + r.integers(0, 2) if area < 40 else 2 + r.integers(0, 2) if area < 95 else (4 if busy else 2) + r.integers(0, 4) if area < 260 else (6 if busy else 3) + r.integers(0, 5) if area < 700 else 5 + r.integers(0, 5))
        b = {"id": i, "p": r2(p), "n": n, "gf": k["gf"] if k else round(3.2 + 0.7 * r.random() * (n > 3), 2), "fh": k["fh"] if k else round(2.8 + 0.35 * r.random(), 2)}
        if near:
            solid.fill(p)
        else:
            b["far"] = 1
        if k:
            b.update({x: k[x] for x in ("skin", "wall", "win", "tint", "shops", "band", "top") if x in k})
            if "ground" in k:                                      # from metres of the video to places on the plan, seen from the street
                b["ground"] = [[*(round(float(v), 2) for e in (a, c) for v in own.at(tie(e))), what] for a, c, what in k["ground"]]
            for x, w in (("north", -1), ("south", 1)):                 # what the side towards the crossing is, all along
                if x in k:
                    t = own.th(min(np.arange(0.0, own.s[-1], 1.0), key=lambda s: math.dist(own.raw(s), p.mean(axis=0))))
                    for a, c in zip(p, np.roll(p, -1, axis=0)):
                        L = math.dist(a, c)
                        if L > 3 and w * ((c[1] - a[1]) * math.cos(t) - (c[0] - a[0]) * math.sin(t)) / L > 0.8:
                            b["ground"].append([*r2(a), *r2(c), k[x]])
            for x in ("board", "flag", "stack"):
                if x in k:
                    v = list(k[x])
                    if x == "board":
                        v = [v[0], *(round(float(z), 2) for e in v[1:3] for z in own.at(tie(e))), *v[3:]]
                    elif x == "flag":
                        v = [v[0], *(round(float(z), 2) for z in own.at(tie(v[1])))]
                    else:
                        v = [*(round(float(z), 2) for z in own.at(tie(v[0]))), v[1]]
                    b[x] = v
        out.append(b)
    return out, solid


def clear(own, q, least=3.05):
    """The walls on the left stand at least this far from the car's line (the video shows 3.2 m, the map a little less)."""
    s = min(np.arange(0.0, own.s[-1], 0.5), key=lambda s: math.dist(own.raw(s), q))
    t = own.th(s)
    d = (q - own.raw(s)) @ np.array([-math.sin(t), math.cos(t)])
    return own.at(s, least) if 1.2 < d < least and 0 < s < own.s[-1] - 5 else q


def tie(e):
    return float(np.interp(e, [a for a, _ in V.TIE], [b for _, b in V.TIE]))


def things(own):
    """The survey's things on the plan: k what, x y th the place and the way the street goes there, s its side (1 left, -1
    right), long ones with p, a polyline along the street; v whatever else the survey says."""
    out = []
    P = lambda s, d: r2(own.at(s, d))  # noqa: E731
    for t in V.THINGS:
        k = t[0]
        if k in ("hedge", "guard", "net", "louver", "steelfence", "wallgate", "bikes", "planter"):
            a, b, d = tie(t[1]), tie(t[2]), t[3]
            n = max(1, round((b - a) / 3))
            out.append({"k": k, "p": [P(a + (b - a) * i / n, d) for i in range(n + 1)], "s": 1 if d > 0 else -1, "v": t[4:]})
        else:
            s, d, v = (tie(t[2]), t[3], [t[1], *t[4:]]) if k == "car" else (tie(t[1]), t[2], t[3:])
            x, y = P(s, d)
            out.append({"k": k, "x": x, "y": y, "th": round(own.th(s), 3), "s": 1 if d > 0 else -1, "v": v})
    return out


def lots(m, own, land):
    """What the ground beside the streets is: paved lots, the park, the bed of the railway, and yards for the rest."""
    KIND = {"parking": "lot", "forest": "green", "grass": "green", "park": "green", "garden": "green", "wood": "green", "railway": "ballast"}
    masks = {k: Mask() for k in ("ballast", "green", "lot")}
    for i, w in m.w.items():
        k = KIND.get(next((w["tags"][x] for x in ("amenity", "landuse", "leisure", "natural") if w["tags"].get(x) in KIND), None))
        if k and w["nodes"][0] == w["nodes"][-1]:
            masks[k].fill(m.line(i))
        if w["tags"].get("railway") == "rail":
            masks["ballast"].strip(m.line(i), 4.4)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    masks["ballast"].a = cv2.morphologyEx(masks["ballast"].a, cv2.MORPH_CLOSE, k)
    S = np.arange(125.0, 352.0, 3.0)                                 # the park between the path and the railway
    masks["green"].fill(np.array([own.at(s, -7.6) for s in S] + [own.at(s, -26) for s in S][::-1]))
    masks["lot"].fill(np.array([own.at(s, d) for s, d in ((257.5, 2.45), (276.8, 2.45), (276.8, 20.0), (257.5, 20.0))]))
    out, left = {}, land.copy()
    for k in ("lot", "ballast", "green"):
        out[k] = masks[k].a & left
        left &= 1 - out[k]
    return {**out, "yard": left}


def right_of_way(data, side, street):
    """Before the station it is the street that stops (its line and its sign are in the video): the side road there goes
    first, and loses the sign and the paint which the general rule (the longer road goes first) gave it."""
    c, node = np.array(data["roads"][side]["center"], float), data["roads"][street]["b"]
    J = next(j for j in data["junctions"] if j["id"] == node)
    if math.dist(c[-1], J["pos"]) < math.dist(c[0], J["pos"]):
        c = c[::-1]
    u, w = (c[1] - c[0]) / math.dist(c[0], c[1]), data["roads"][side]["half_width"]
    def there(p):  # noqa: E306
        q = np.mean(np.asarray(p, float), axis=0) - c[0]
        return -1.0 < q @ u < 9.0 and abs(q[0] * u[1] - q[1] * u[0]) < w
    data["markings"] = [q for q in data["markings"] if not there(q)]
    data["stop_signs"] = [q for q in data["stop_signs"] if math.dist(q["pole"], c[0]) > 6]
    J["minor"] = [street]                                            # read by web/src/traffic.js


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "towns"))
    a = ap.parse_args()
    m = Map(os.path.join(ROOT, "data", "osm", "osm_omori.json"))
    J, R, own = ways(m)
    town = town_of(J, R)
    blds, solid = houses(m, own)
    for i in (222299343, 221599556, 222302053, 222302055, 221603579):      # the station's and the car park's own ground
        if i != 222299343:                                             # (the bridge to the platforms is overhead)
            solid.fill(m.line(i))
    road, walk = ground(m, town, own, solid)
    paint(town, own, m)
    data = export_town(town)
    right_of_way(data, *([i for i, x in enumerate(R) if x[0] == k][n] for k, n in (("cross", 0), ("street", 2))))
    raster, pad = Raster(BOX, RES), int(30 / RES)
    cut = lambda q: q[pad:pad + raster.H, pad:pad + raster.W]  # noqa: E731
    data["surfaces"] = {"road": trace_shapes(cut(road.a), raster, 4.0), "sidewalk": trace_shapes(cut(walk.a), raster, 2.0)}
    data["bbox"], data["origin"], data["far_town"] = list(BOX), [150.0, 200.0], False
    data["source"] = {"osm": "data/osm/osm_omori.json", "survey": "scripts/omori_survey.py"}
    data["attribution"] = "© OpenStreetMap contributors (ODbL)"
    data["streets"] = {k: [i for i, x in enumerate(R) if x[0] == k] for k in dict.fromkeys(x[0] for x in R)}
    rails = [r2(m.line(i)) for i, w in m.w.items() if w["tags"].get("railway") == "rail"]
    named = {k: r2(m.line(i)[:-1]) for k, i in {"station": 222299343, "cafe": 221599556, "carpark": 222302053, "carpark2": 222302055, "toilets": 221603579, "platform": 179242077}.items()}
    trees = [r2(m.n[i]) for i, t in m.tag.items() if t.get("natural") == "tree"]
    rows = [r2(m.line(i)) for i, w in m.w.items() if w["tags"].get("natural") == "tree_row"]
    data["omori"] = {"houses": blds, "things": things(own), "rails": rails, "named": named, "trees": trees, "rows": rows, "isles": [[*a, *b, w] for a, b, w in ISLES],
                     "ground": {k: trace_shapes(cut(g), raster, 1.5) for k, g in lots(m, own, 1 - (road.a | walk.a)).items()}, "own": r2([own.raw(s) for s in np.arange(0, own.s[-1], 2.0)])}
    path = os.path.join(a.out, f"town_omori_{VERSION}.json")
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    for (k, x, y, p, _), rd in zip(R, town.roads):
        print(f"{k:7} {x:3} -> {y:3} {rd.length:6.1f} m")
    print(len(blds), "houses,", len(data["omori"]["things"]), "things,", os.path.getsize(path), "bytes")
    return town, road, walk, solid


if __name__ == "__main__":
    main()
