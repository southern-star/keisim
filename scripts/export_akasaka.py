#!/usr/bin/env python3
"""赤坂 (Minato, Tokyo): the three streets of 赤坂 for KeiSim Next (web/next, ?place=akasaka).

    uv run scripts/export_akasaka.py          # -> web/towns/town_akasaka_v1.json and web/towns/akasaka_v1.bin

みすじ通り (one way north, stone setts), 一ツ木通り (one way south) and 赤坂通り (both ways, signals), the two streets that tie
them together, and エスプラナード赤坂通り beside them. Which street goes where, and in which direction, is OpenStreetMap's
(data/osm/osm_akasaka.json). What is measured is PLATEAU's, the 3D city model of the Ministry of Land, Infrastructure,
Transport and Tourism (港区 2025, CityGML), read as scripts/export_ginza.py reads it: the outlines of the carriageways and
sidewalks, the middle of every street, and the buildings with their height, the steps of their roofs and their storeys. The
eight files (bldg and tran of the meshes 53394508, 09, 18 and 19, 45 MB) are fetched once into --cache and not kept in git. No
textures and no names of buildings are taken. What the houses look like along the way round is told by a survey of a driving
video (scripts/akasaka_survey.py).

Map data (c) OpenStreetMap contributors, ODbL 1.0. Buildings and road surfaces: 国土交通省 PLATEAU（3D都市モデル 東京都港区 2025年度）を加工して作成.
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
from scripts import akasaka_survey as V  # noqa: E402
from scripts import export_ginza as G  # noqa: E402
from scripts.export_town import export_town, r2, trace_shapes  # noqa: E402

VERSION, SEED = "v1", 8207
G.ORIGIN = (35.6738, 139.7370)        # latitude, longitude of the plan's (0, 0)
G.BOX = BOX = (-230.0, -240.0, 250.0, 420.0)  # west, south, east, north [m]: what is drawn in full
G.PLATEAU = ("https://assets.cms.plateau.reearth.io/assets/ea/d75459-6d62-4a1f-8081-317603bd5f8d/"
             "13103_minato-ku_pref_2025_citygml_1_op/udx/")
SHEETS = ("53394508", "53394509", "53394518", "53394519")
RES, KMH = G.RES, 1 / 3.6

# the streets in the direction of their traffic: the ways of the map one after another, and the kind of road
STREETS = {
    "akasaka": ([548879640, 772808948], "main"), "hitotsugi": ([40969711], "one"), "biz": ([48682925], "two"),
    "misuji": ([40969712, 560240403, 145661178], "sett"), "north": ([40969741], "sett"), "middle": ([40969714], "sett"),
    "esplanade": ([40969713], "sett")}
SIGNALS = {("akasaka", "biz")}
ARM = 58.0                            # m: how far the streets go on beyond the outermost junctions


def read_roads(path):
    return G.read_roads(path)         # (named here, so that the worker processes have this file's BOX and ORIGIN)


def read_buildings(path):
    return G.read_buildings(path)


def arc(p):
    return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])


class Line:
    """A polyline by its length: at(s) the point, u(s) its direction, over a few metres."""

    def __init__(self, p):
        self.p = np.asarray(p, float)
        self.s = arc(self.p)
        self.L = float(self.s[-1])

    def at(self, s):
        return np.stack([np.interp(s, self.s, self.p[:, 0]), np.interp(s, self.s, self.p[:, 1])], -1)

    def u(self, s, h=2.0):
        d = self.at(np.minimum(np.asarray(s) + h, self.L)) - self.at(np.maximum(np.asarray(s) - h, 0))
        return d / np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-9)[..., None]


def middle(road, line, s0, s1, reach=14.0):
    """The middle of the carriageway along a street of the map between two junctions, and its width: measured across it every
    metre away from the junctions, smoothed, and drawn on straight into them."""
    S = np.arange(s0, s1 + 0.01, 1.0)
    P, U = line.at(S), line.u(S, 4.0)
    N = np.stack([-U[:, 1], U[:, 0]], 1)
    d = np.arange(0.0, reach, RES)
    off, wide = np.full(len(S), np.nan), np.full(len(S), np.nan)
    for i, (p, n) in enumerate(zip(P, N)):
        if min(S[i] - s0, s1 - S[i]) < min(9.0, (s1 - s0) * 0.3) or not road.at(*p):
            continue
        e = [d[np.argmin(road.at(p[0] + k * n[0] * d, p[1] + k * n[1] * d))] for k in (1, -1)]
        off[i], wide[i] = (e[0] - e[1]) / 2, e[0] + e[1]
    w = float(np.nanmedian(wide))
    ok = np.abs(wide - w) < 0.9
    o = np.interp(S, S[ok], off[ok])
    k = np.hanning(17)
    o = np.convolve(np.pad(o, 8, mode="edge"), k / k.sum(), "valid")
    return P + N * o[:, None], w


def network(osm, road):
    """Junction centres, and the blocks of the streets between them (a -> b in the direction of the traffic). Streets meet
    where they share a node of the map."""
    by = {e["id"]: e for e in osm["elements"]}
    ids, line = {}, {}
    for k, (ways, _) in STREETS.items():
        n = []
        for w in ways:
            n += by[w]["nodes"] if not n else by[w]["nodes"][1:]
        ids[k], line[k] = n, Line([G.xy(by[i]["lat"], by[i]["lon"]) for i in n])
    met = {}
    for k, n in ids.items():
        for i in set(n):
            met.setdefault(i, set()).add(k)
    met = {i: s for i, s in met.items() if len(s) > 1}
    blocks, foot = [], {}
    for k, n in ids.items():
        on = [(float(line[k].s[j]), i) for j, i in enumerate(n) if i in met]
        ends = [(max(0.0, on[0][0] - ARM), (k, "from")), *on, (min(on[-1][0] + ARM, line[k].L), (k, "to"))]
        for (s0, a), (s1, b) in zip(ends, ends[1:]):
            if s1 - s0 < 16:          # the street begins or ends at the junction
                continue
            p, w = middle(road, line[k], s0, s1)
            blocks.append({"street": k, "a": a, "b": b, "p": p, "w": w})
            for q, i in ((0, a), (-1, b)):
                j = min(14, len(p) // 3)
                v = p[j] - p[0] if q == 0 else p[-1] - p[-1 - j]
                foot.setdefault(a if q == 0 else b, []).append((p[j if q == 0 else -1 - j], v / math.hypot(*v)))
    nodes = {}
    for i, f in foot.items():         # the point nearest to the middle lines that meet there
        if len(f) == 1:
            nodes[i] = next(b["p"][0 if b["a"] == i else -1] for b in blocks if i in (b["a"], b["b"]))
            continue
        A, y = np.eye(2) * 0.05, 0.05 * np.mean([c for c, _ in f], axis=0)
        for c, v in f:
            q = np.eye(2) - np.outer(v, v)
            A, y = A + q, y + q @ c
        e = by[i]
        nodes[i] = np.linalg.solve(A, y) if len(f) > 2 else np.array(G.xy(e["lat"], e["lon"]))
    for b in blocks:                  # and the line bends into that point over the last metres
        p, L = b["p"], len(b["p"])
        for i, q in ((b["a"], p[0].copy()), (b["b"], p[-1].copy())):
            m = min(16, L // 2)
            t = np.zeros(L)
            t[:m] = (np.cos(np.arange(m) / m * math.pi) + 1) / 2
            p += (t if i == b["a"] else t[::-1])[:, None] * (nodes[i] - q)
        c = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), 0.06, False).reshape(-1, 2).astype(float)
        c[0], c[-1] = nodes[b["a"]], nodes[b["b"]]
        b["pts"] = c
    name = {i: "/".join(sorted(met[i])) if i in met else "/".join(i) for i in nodes}
    return nodes, blocks, met, name


def spec(kind, w):
    """The cross-section of a block whose carriageway is w wide."""
    if kind == "main":
        return RoadSpec("main", 3.0, w / 2 - 3.0, 3.0, 40 * KMH, "yellow", "none")
    if kind == "two":
        return RoadSpec("main", 3.0, max(0.3, w / 2 - 3.0), 3.0, 30 * KMH, "dashed", "none")
    return RoadSpec("street" if kind == "one" else "residential", 3.2, w / 2 - 1.6, 2.5 if kind == "one" else 0.0, (30 if kind == "one" else 20) * KMH, "none", "none", oneway=True)


def town_of(nodes, blocks, met, name):
    cfg = town_config()
    index = {n: i for i, n in enumerate(nodes)}
    roads = [(index[b["a"]], index[b["b"]], b["pts"], spec(STREETS[b["street"]][1], b["w"])) for b in blocks]
    lights = {index[i] for i, s in met.items() if any(set(q) <= s for q in SIGNALS)}
    t = Town.from_graph(SEED, cfg, [nodes[n] for n in nodes], roads, lights, [], name=f"akasaka_{VERSION}", zebras=zebras(blocks, name))
    t.max_vehicle_dims, t.extra_lots, t.trees = (5.4, 1.9), False, []
    return t


def surfaces(cache):
    paths = [G.fetch(f"{k}/{m}_{k}", cache) for k in ("bldg", "tran") for m in SHEETS]
    n = len(SHEETS)
    with cf.ProcessPoolExecutor(8) as ex:
        a, b = ex.map(read_buildings, paths[:n]), ex.map(read_roads, paths[n:])
        found, areas = [f for r in a for f in r], [f for r in b for f in r]
    road, walk = G.Mask(), G.Mask()
    for code, q in areas:
        (road if code in ("1000", "1020") else walk).fill(q)
    road.a = cv2.morphologyEx(road.a, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return found, road, walk


def read_towers(path):
    """What stands high round the box: simple outlines for the skyline."""
    G.BOX = (-900, -900, 900, 1100)
    x0, y0, x1, y1 = BOX
    out = []
    for b in G.read_buildings(path):
        h, (x, y) = b["h"] or b["z1"] - b["z0"], b["ring"][:, :2].mean(0)
        p = G.simple(b["ring"], 1.5) if h > (32 if x0 - 150 < x < x1 + 150 and y0 - 150 < y < y1 + 150 else 48) else None
        if p is not None and not (x0 - 5 < x < x1 + 5 and y0 - 5 < y < y1 + 5):
            out.append({"p": r2(p), "h": round(h, 1), "floors": b["floors"]})
    return out


def towers(cache):
    with cf.ProcessPoolExecutor(4) as ex:
        return [t for r in ex.map(read_towers, [G.fetch(f"bldg/{m}_bldg", cache) for m in SHEETS]) for t in r]


# ---------------------------------------------------------------------- the survey on the plan
LINES = {                             # the ways of the survey: blocks, one after the other
    "misuji": [("misuji", "middle/misuji", "misuji/north")], "hitotsugi": [("hitotsugi", "hitotsugi/north", "biz/hitotsugi/middle")],
    "biz": [("biz", "biz/hitotsugi/middle", "akasaka/biz")], "north": [("north", "misuji/north", "hitotsugi/north")], "middle": [("middle", "biz/hitotsugi/middle", "middle/misuji")],
    "akasaka": [("akasaka", "akasaka/biz", "akasaka/misuji"), ("akasaka", "akasaka/misuji", "akasaka/esplanade"), ("akasaka", "akasaka/esplanade", "akasaka/to")]}


def block(blocks, name, k, a, b):
    return next(i for i, q in enumerate(blocks) if (q["street"], name[q["a"]], name[q["b"]]) == (k, a, b))


def lines(blocks, name):
    out = {}
    for k, l in LINES.items():
        p = []
        for q in l:
            v = blocks[block(blocks, name, *q)]["pts"].tolist()
            p += v if not p else v[1:]
        out[k] = Line(p)
    return out


def zebras(blocks, name):
    return [(block(blocks, name, *LINES[k][max(0, i - 1)] if k == "akasaka" else LINES[k][0]), s) for k, i, s in V.ZEBRAS]


def frontage(line, ring, side, reach=13.0):
    """Which stretch of a street a house takes up on one side: (from, to, how far its wall is from the middle), or None."""
    S = np.arange(0.0, line.L, 0.5)
    P, U = line.at(S), line.u(S)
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


def extra(way):
    """Houses of the video on plots that are empty in the 3D city model."""
    out = []
    for k, e, s0, s1, front, back, n, fh in V.EXTRA:
        w, side = way[k], 1 if e == "L" else -1
        at = lambda s, d: w.at(s) + np.array([-1, 1]) * w.u(s)[::-1] * side * d  # noqa: B023, E731
        p = np.array([at(s0, front), at(s1, front), at(s1, back), at(s0, back)])
        out.append({"p": p if side > 0 else p[::-1], "n": n, "fh": fh})
    return out


def looks(blds, way):
    """{number of the house: what the survey says of it}, with the pieces of the ground floor as points of the plan."""
    out, reach = {}, {}
    for k, e, s, look in V.HOUSES:
        side = 1 if e == "L" else -1
        if (k, side) not in reach:
            reach[k, side] = [(i, f) for i, b in enumerate(blds) if (f := frontage(way[k], b["p"], side))]
        near = [(max(f[0] - s, s - f[1], 0) * 2 + f[2], i, f) for i, f in reach[k, side] if f[0] - 3 < s < f[1] + 3]
        if not near:
            print("no house at", k, e, s)
            continue
        _, i, (a, b, d) = min(near)
        q = {x: y for x, y in look.items() if x != "ground"}
        at = lambda t: r2(way[k].at(t) + np.array([-1, 1]) * way[k].u(t)[::-1] * side * d)  # noqa: B023, E731
        q["ground"] = [[*at(a + (b - a) * u if side > 0 else b - (b - a) * u), *at(a + (b - a) * v if side > 0 else b - (b - a) * v), w] for u, v, w in look["ground"]]
        if i in out:                  # a corner house that two streets tell of
            out[i]["ground"] += q["ground"]
        else:
            out[i] = q
    return out


def things(way):
    out = []
    for k, st, s, d, *v in V.THINGS:
        w = way[st]
        at = lambda t: r2(w.at(t) + np.array([-1, 1]) * w.u(t)[::-1] * d)  # noqa: B023, E731
        u = w.u(s)
        o = {"k": k, "th": round(math.atan2(u[1], u[0]), 3), "s": 1 if d >= 0 else -1, "st": st}
        if k in ("hoarding", "bikes", "planter", "rail"):
            e = v.pop(0)
            n = max(1, round((e - s) / 3))
            o["p"] = [at(s + (e - s) * i / n) for i in range(n + 1)]
        else:
            o["x"], o["y"] = at(s)
        out.append({**o, "v": v})
    return out


def strip(mask, p, w):
    q = np.stack([(p[:, 0] - mask.x0) / RES, (mask.y1 - p[:, 1]) / RES], 1)
    cv2.polylines(mask.a, [np.round(q).astype(np.int32)], False, 1, max(1, int(w / RES)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "plateau"))
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "towns"))
    a = ap.parse_args()
    found, road, walk = surfaces(a.cache)
    with open(os.path.join(ROOT, "data", "osm", "osm_akasaka.json")) as f:
        osm = json.load(f)
    nodes, blocks, met, name = network(osm, road)
    for b in blocks:                  # hairline gaps between the sheets, and crossings laid like a sidewalk, are road
        strip(road, b["p"], b["w"] - 0.8)
    found = G.clear(found, road, blocks)
    walk.a = cv2.morphologyEx(road.a | walk.a, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & (1 - road.a)
    setts, plain = G.Mask(), G.Mask()
    for b in blocks:                  # みすじ通り and the streets across it are laid with stone, up to 一ツ木通り
        if b["street"] in ("north", "middle") or (b["street"] == "misuji" and "akasaka" not in name[b["a"]] and "from" not in name[b["a"]]):
            strip(setts, b["p"], b["w"] + 3)
        elif b["street"] in ("hitotsugi", "biz", "akasaka", "esplanade"):
            strip(plain, b["p"], b["w"] + 0.6)
    setts.a &= road.a & (1 - plain.a)
    town = town_of(nodes, blocks, met, name)
    data = export_town(town)
    R, pad = Raster(BOX, RES), int(20 / RES)
    cut = lambda m: m[pad:pad + R.H, pad:pad + R.W]  # noqa: E731
    data["surfaces"] = {"road": trace_shapes(cut(road.a), R, 4.0), "sidewalk": trace_shapes(cut(walk.a), R, 2.0)}
    data["bbox"], data["origin"], data["far_town"] = list(BOX), [0.0, 0.0], False
    data["source"] = {"osm": "data/osm/osm_akasaka.json", "plateau": "13103 港区 2025", "survey": "scripts/akasaka_survey.py"}
    data["attribution"] = "© OpenStreetMap contributors (ODbL) / 国土交通省 PLATEAU を加工して作成"
    data["streets"] = {k: [i for i, b in enumerate(blocks) if b["street"] == k] for k in STREETS}
    blds, way = G.buildings(found, road, walk), lines(blocks, name)
    more = extra(way)
    look = looks(blds + more, way)
    trees = [r2(G.xy(e["lat"], e["lon"])) for e in osm["elements"] if e["type"] == "node" and e.get("tags", {}).get("natural") == "tree"]
    x0, y0, x1, y1 = BOX
    data["akasaka"] = {"looks": {i: q for i, q in look.items() if i < len(blds)}, "things": things(way), "trees": [t for t in trees if x0 < t[0] < x1 and y0 < t[1] < y1],
                       "extra": [{"p": r2(b["p"]), "n": b["n"], "fh": b["fh"], **look.get(len(blds) + i, {})} for i, b in enumerate(more)], "towers": towers(a.cache),
                       "ways": {k: r2(w.at(np.arange(0, w.L, 2.0))) for k, w in way.items()},
                       "setts": trace_shapes(cut(setts.a), R, 2.0)}
    raw = G.pack(blds)
    path = os.path.join(a.out, f"town_akasaka_{VERSION}.json")
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(a.out, f"akasaka_{VERSION}.bin"), "wb") as f:
        f.write(raw)
    for b in blocks:
        print(f"{b['street']:10} {name[b['a']]:22} -> {name[b['b']]:22} {arc(b['pts'])[-1]:6.1f} m, {b['w']:.1f} m wide")
    print(len(nodes), "junctions,", len(blocks), "blocks,", len(blds), "buildings,", len(data["akasaka"]["looks"]), "of them surveyed,", len(raw), "+", os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
