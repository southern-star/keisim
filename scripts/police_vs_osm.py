#!/usr/bin/env python3
"""Check the OpenStreetMap extract of a real town against the police's traffic regulations (JARTIC open data).

    uv run scripts/police_vs_osm.py extract --zip typeD_tokyo.zip --name osm_nishioi    # the box's rows -> data/police/
    uv run scripts/police_vs_osm.py compare --name osm_nishioi                          # tables and the two lists
    uv run scripts/police_vs_osm.py lanes --zip typeD_tokyo.zip --names osm_nishioi     # lane regulations, counted
    uv run scripts/police_vs_osm.py look --name osm_nishioi --at 35.61290 139.72486     # one junction, by hand

The police data is 交通規制情報 of the Japan Road Traffic Information Center (data/police/README.md: where it
comes from, its licence, what the comparison found). One ZIP per prefecture, one Shift-JIS CSV of 170 columns in it;
the columns used here are the regulation code (11), the place as "lon lat;lon lat;..." (23), and for a junction the
entry point (34) and the allowed exits (38).

`extract` keeps the rows that touch the town's box (keisim.realworld.OSM_BOXES) for the one-way / turn codes and the
lane codes, as data/police/<name>_<YYYYMM>.csv. JARTIC keeps the newest month only, so this file is what makes
`compare` repeatable. `lanes` counts the lane regulations of the whole ZIP and of the boxes.

`compare` reads that file and data/osm/<name>.json (+ <name>_restrictions.json) and writes

- <name>_oneway_diff.csv: every OSM way that the police or OSM call one-way, with the metres inside the box where
  they agree, point opposite ways, or only one of them has it;
- <name>_turn_diff.csv: every exit arm of every junction approach with a police turn record (指定方向外進行禁止),
  with what the police allow and what the OSM road graph allows (one-way tags and restriction relations).

How the Tokyo records are read (checked against the data, not all of it is in JARTIC's manual):

- A one-way section (code 11) lists its points in the direction that is prohibited when column 39 is 1.
- The police coordinates sit a few metres off OSM, the same way everywhere. `compare` measures that shift from the
  one-way lines (least squares over roads of all headings) and moves the police points by it (--shift to override).
- A turn record (code 12) has its place (23) on the approach, not at the junction's centre. With one allowed point
  (38), the entry point (34) is the centre and the allowed point is the only exit. With several, they draw the
  turn arrow (place, centre, exit) and the entry point lies straight ahead past the centre: going straight is
  allowed too. The last part is an inference: read as "listed exits only" (--listed-only), eight records would ban
  going straight along the police's own one-way streets.
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import math
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict, deque

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from keisim.realworld import OSM_BOXES  # noqa: E402

csv.field_size_limit(1 << 30)                 # a regulation's line can run to hundreds of kilobytes
POLICE_DIR = os.path.join(ROOT, "data", "police")
OSM_DIR = os.path.join(ROOT, "data", "osm")

# columns of the 拡張版標準フォーマット k_2.1 CSV (0-based)
C_CODE, C_KIND, C_NAME, C_DECIDED, C_KEY, C_GEO = 11, 12, 13, 16, 20, 23
C_ENTRY, C_ALLOWED, C_ORDER, C_LENGTH, C_NLANES, C_LANE_DIRS = 34, 38, 39, 132, 140, 144
ONEWAY, TURN = "11", "12"
TURN_CODES = ("11", "12", "13", "51")         # one-way, 指定方向外進行禁止, 車両進入禁止, 転回禁止
LANE_CODES = ("20", "21", "52", "58", "107", "118", "119")   # 車両通行帯, 進路変更禁止, 進行方向別通行区分, ...
OTHER_CODES = ("63", "85", "92", "98", "112", "114")         # stop, crosswalk, stop line, signal, speed (lanes only)

MAIN = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
        "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "road"}
MINOR = {"service", "pedestrian", "track"}
ARTERIAL = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link",
            "secondary_link"}
SHIFT_KINDS = ("residential", "unclassified", "tertiary", "living_street")
PAIR = re.compile(r"(\d{2,3}\.\d+)\s+(\d{2}\.\d+)")

ONEWAY_TOL, ONEWAY_ANGLE = 8.0, 25.0          # a police line within this of an OSM segment, and this parallel
STEP = 5.0                                    # the road graph's step [m]
ARM_MERGE, ARM_MATCH, BACK = 20.0, 35.0, 35.0  # exits this close in bearing are one arm; police exit <-> arm; U-turn


# ---------------------------------------------------------------------------------------------------- geometry
class Local:
    """Metres east / north of the middle of a box (south, west, north, east)."""

    def __init__(self, box):
        self.box = box
        self.lat0, self.lon0 = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        self.kx, self.ky = 111320.0 * math.cos(math.radians(self.lat0)), 110950.0

    def xy(self, lon, lat):
        return ((lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky)

    def ll(self, p):
        return (p[1] / self.ky + self.lat0, p[0] / self.kx + self.lon0)

    def inside(self, p):
        lat, lon = self.ll(p)
        return self.box[0] <= lat <= self.box[2] and self.box[1] <= lon <= self.box[3]

    def pts(self, text, shift=(0.0, 0.0)):
        """The points of a police coordinate field, moved by `shift` [m]."""
        return [(x + shift[0], y + shift[1]) for x, y in (self.xy(float(a), float(b)) for a, b in PAIR.findall(text))]


def bearing(a, b):
    return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360.0


def adiff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def unparallel(h1, h2):
    d = adiff(h1, h2)
    return min(d, 180.0 - d)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def seg_proj(p, a, b):
    """(distance from p to segment a-b, the position 0..1 along it, the nearest point)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    q = (a[0] + t * dx, a[1] + t * dy)
    return dist(p, q), t, q


def along(a, b, f):
    return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)


# ---------------------------------------------------------------------------------------------------- reading
def zip_rows(path):
    """(header, iterator of rows, 'YYYYMM') of the prefecture CSV inside a JARTIC ZIP."""
    z = zipfile.ZipFile(path)
    info = max(z.infolist(), key=lambda i: i.file_size)
    month = re.search(r"_(\d{6})_", info.filename)
    r = csv.reader(io.TextIOWrapper(z.open(info), encoding="cp932", errors="replace", newline=""))
    return next(r), r, month.group(1) if month else "unknown"


def lonlat(text):
    return [(float(a), float(b)) for a, b in PAIR.findall(text)]


def touches(text, box):
    return any(box[1] <= lon <= box[3] and box[0] <= lat <= box[2] for lon, lat in lonlat(text))


def read_police(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        return next(r), list(r)


def oneway_of(tags):
    v = tags.get("oneway")
    if v in ("yes", "true", "1"):
        return 1
    if v in ("-1", "reverse"):
        return -1
    if v is None and (tags.get("junction") == "roundabout" or tags.get("highway") == "motorway"):
        return 1
    return 0


def load_osm(path, loc, kinds=MAIN | MINOR):
    """nodes: id -> (x, y); ways: id -> {"id", "nodes", "tags", "ow": +1 along the nodes / -1 against / 0 two-way}."""
    osm = json.load(open(path, encoding="utf-8"))
    nodes = {e["id"]: loc.xy(e["lon"], e["lat"]) for e in osm["elements"] if e["type"] == "node"}
    ways = {}
    for e in osm["elements"]:
        t = e.get("tags", {})
        if e["type"] == "way" and t.get("highway") in kinds and t.get("area") != "yes":
            ways[e["id"]] = {"id": e["id"], "nodes": [n for n in e["nodes"] if n in nodes], "tags": t,
                             "ow": oneway_of(t)}
    return nodes, ways


def group_of(highway):
    return "arterial" if highway in ARTERIAL else "minor" if highway in MINOR else "local"


def write_csv(path, head, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(head)
        w.writerows(rows)
    print(f"wrote {os.path.relpath(path, ROOT)} ({len(rows)} rows)")


# ---------------------------------------------------------------------------------------------------- one-way
def oneway_segments(rows, loc, shift):
    """The police one-way sections as segments (a, b, key) that run the way traffic may go."""
    segs = []
    for r in rows:
        if r[C_CODE] != ONEWAY:
            continue
        p = loc.pts(r[C_GEO], shift)
        if r[C_ORDER].strip() == "1":         # stored in the prohibited direction
            p = p[::-1]
        segs += [(a, b, r[C_KEY]) for a, b in zip(p, p[1:]) if dist(a, b) > 0.5]
    return segs


def estimate_shift(rows, loc, nodes, ways):
    """The (east, north) metres that bring the police one-way lines onto OSM's local roads. Each sample only knows
    the gap across its road, so the fit needs roads of several headings."""
    osm = [(nodes[a], nodes[b]) for w in ways.values() if w["tags"]["highway"] in SHIFT_KINDS
           for a, b in zip(w["nodes"], w["nodes"][1:])]
    sxx = sxy = syy = bx = by = 0.0
    gaps = []
    for r in rows:
        if r[C_CODE] != ONEWAY:
            continue
        p = loc.pts(r[C_GEO])
        for a, b in zip(p, p[1:]):
            if dist(a, b) < 8.0:
                continue
            for f in (0.25, 0.5, 0.75):
                m = along(a, b, f)
                if not loc.inside(m):
                    continue
                best = None
                for c, d in osm:
                    gap, t, q = seg_proj(m, c, d)
                    if gap > 12.0 or not 0.02 < t < 0.98 or unparallel(bearing(c, d), bearing(a, b)) > 15.0:
                        continue
                    if best is None or gap < best[0]:
                        best = (gap, q)
                if best is None:
                    continue
                gaps.append(best[0])
                if best[0] < 1e-6:
                    continue
                nx, ny = (best[1][0] - m[0]) / best[0], (best[1][1] - m[1]) / best[0]
                sxx, sxy, syy = sxx + nx * nx, sxy + nx * ny, syy + ny * ny
                bx, by = bx + nx * best[0], by + ny * best[0]
    det = sxx * syy - sxy * sxy
    if len(gaps) < 10 or abs(det) < 1e-6:
        return (0.0, 0.0), len(gaps)
    return ((syy * bx - sxy * by) / det, (sxx * by - sxy * bx) / det), len(gaps)


def compare_oneway(loc, nodes, ways, pseg):
    """(km per (group, class), per-way records, police length per kind of OSM road it lies on)."""
    def match(m, heading):
        best = None
        for a, b, key in pseg:
            d, _, _ = seg_proj(m, a, b)
            if d > ONEWAY_TOL:
                continue
            da = adiff(bearing(a, b), heading)
            if min(da, 180.0 - da) > ONEWAY_ANGLE:
                continue
            if best is None or d < best[0]:
                best = (d, 1 if da <= 90.0 else -1, key)
        return best

    total, per_way = defaultdict(float), []
    for w in ways.values():
        acc, keys = Counter(), set()
        for a, b in zip(w["nodes"], w["nodes"][1:]):
            pa, pb = nodes[a], nodes[b]
            length = dist(pa, pb)
            if length < 0.5:
                continue
            n = max(1, int(length // 10))
            for i in range(n):
                m = along(pa, pb, (i + 0.5) / n)
                if not loc.inside(m):
                    continue
                hit = match(m, bearing(pa, pb))
                if hit:
                    keys.add(hit[2])
                if w["ow"]:
                    c = "osm_only" if hit is None else "agree" if hit[1] == w["ow"] else "opposite"
                else:
                    c = "both_twoway" if hit is None else "police_only"
                acc[c] += length / n
        g = group_of(w["tags"]["highway"])
        for c, m in acc.items():
            total[(g, c)] += m
        if any(acc[c] >= 1.0 for c in ("agree", "opposite", "police_only", "osm_only")):
            per_way.append((w, g, acc, sorted(keys)))
    segs = [(nodes[a], nodes[b], w) for w in ways.values() for a, b in zip(w["nodes"], w["nodes"][1:])]
    cover = defaultdict(float)
    for a, b, _ in pseg:
        length = dist(a, b)
        n = max(1, int(length // 5))
        for i in range(n):
            m = along(a, b, (i + 0.5) / n)
            if not loc.inside(m):
                continue
            best = None
            for pa, pb, w in segs:
                d, _, _ = seg_proj(m, pa, pb)
                if d <= ONEWAY_TOL and unparallel(bearing(pa, pb), bearing(a, b)) <= ONEWAY_ANGLE \
                        and (best is None or d < best[0]):
                    best = (d, w)
            cover["no OSM road" if best is None else group_of(best[1]["tags"]["highway"])] += length / n
    return total, per_way, cover


# ---------------------------------------------------------------------------------------------------- turns
class Graph:
    """The roads as directed steps of <= STEP metres: P node -> (x, y), E (u, v) -> (way, legal), out u -> [v].
    `legal` is False against a one-way. Restriction relations (from way, via node, to way) are kept apart."""

    def __init__(self, nodes, ways, relations=()):
        self.P, self.E, self.out = dict(nodes), {}, defaultdict(list)
        fresh = -1
        for w in ways.values():
            for a, b in zip(w["nodes"], w["nodes"][1:]):
                pa, pb = self.P[a], self.P[b]
                n = max(1, int(math.ceil(dist(pa, pb) / STEP)))
                chain = [a]
                for i in range(1, n):
                    self.P[fresh] = along(pa, pb, i / n)
                    chain.append(fresh)
                    fresh -= 1
                chain.append(b)
                for u, v in zip(chain, chain[1:]):
                    self.E[(u, v)] = (w, w["ow"] >= 0)
                    self.out[u].append(v)
                    self.E[(v, u)] = (w, w["ow"] <= 0)
                    self.out[v].append(u)
        self.ban, self.only = defaultdict(set), {}
        for r in relations:
            m = {x["role"]: x["ref"] for x in r["members"]}
            kind = r.get("tags", {}).get("restriction", "")
            if not {"from", "via", "to"} <= set(m):
                continue
            if kind.startswith("no_"):
                self.ban[(m["from"], m["via"])].add(m["to"])
            elif kind.startswith("only_"):
                self.only[(m["from"], m["via"])] = m["to"]

    def turn_ok(self, w1, v, w2):
        if w2["id"] in self.ban.get((w1["id"], v), ()):
            return False
        only = self.only.get((w1["id"], v))
        return only is None or only == w2["id"]

    def approach_edge(self, place, heading):
        """The directed step nearest to a police record's place that heads the record's way (roads before
        service roads)."""
        best = None
        for (u, v), (w, _) in self.E.items():
            if dist(self.P[u], place) > 25.0:
                continue
            d, _, _ = seg_proj(place, self.P[u], self.P[v])
            if d > 10.0 or adiff(bearing(self.P[u], self.P[v]), heading) > 40.0:
                continue
            key = (w["tags"]["highway"] in MINOR, d)
            if best is None or key < best[0]:
                best = (key, (u, v))
        return best and best[1]

    def exits(self, start, centre, radius, d_place, mode):
        """Where the paths from the directed step `start` leave the circle around the junction:
        [(bearing from the centre, way, point, heading)]. mode "phys" ignores one-way and restrictions, "oneway"
        obeys one-way, "full" obeys the restriction relations too. No U-turn at a node."""
        P, seen, res = self.P, {start}, []
        q = deque([(start, dist(P[start[1]], centre) <= radius, 0)])
        while q:
            (u, v), inside, depth = q.popleft()
            if depth > 60:
                continue
            w1 = self.E[(u, v)][0]
            for x in self.out[v]:
                if x == u or (v, x) in seen:
                    continue
                w2, legal = self.E[(v, x)]
                if mode != "phys" and not legal:
                    continue
                if mode == "full" and not self.turn_ok(w1, v, w2):
                    continue
                dv, dx = dist(P[v], centre), dist(P[x], centre)
                if inside or dv <= radius:
                    if dx > radius:
                        res.append((bearing(centre, P[x]), w2, P[x], bearing(P[v], P[x])))
                        continue
                    seen.add((v, x))
                    q.append(((v, x), True, depth + 1))
                elif dx <= dv + 1.0 and dx <= d_place + 25.0:        # still on the way to the junction
                    seen.add((v, x))
                    q.append(((v, x), dx <= radius, depth + 1))
        return res


def turn_records(rows, loc, shift, straight=True):
    """One dict per police turn record: place, junction centre, entry heading, allowed exit points."""
    recs = []
    for r in rows:
        if r[C_CODE] != TURN:
            continue
        place, entry, allowed = loc.pts(r[C_GEO], shift), loc.pts(r[C_ENTRY], shift), loc.pts(r[C_ALLOWED], shift)
        if not (place and entry and allowed):
            continue
        j, a = place[0], entry[0]
        if len(allowed) == 1:
            centre, ex = a, allowed
        else:                                # the centre is the arrow's point on the line from the place ahead
            dx, dy = a[0] - j[0], a[1] - j[1]
            l2 = dx * dx + dy * dy
            cand = []
            for s in allowed:
                t = ((s[0] - j[0]) * dx + (s[1] - j[1]) * dy) / l2
                perp = abs(dx * (s[1] - j[1]) - dy * (s[0] - j[0])) / math.sqrt(l2)
                if perp < 3.5 and 0.1 < t < 1.1 and dist(s, j) > 2.0:
                    cand.append((t, s))
            centre = min(cand)[1] if cand else a
            ex = [s for s in allowed if dist(s, j) > 3.0 and dist(s, centre) > 3.0]
            if straight and dist(a, centre) > 3.0:
                ex.append(a)
        recs.append({"J": j, "C": centre, "h": bearing(j, a), "ex": ex, "keys": [r[C_KEY]]})
    groups = []                              # records of one approach, their exits together
    for rc in recs:
        for g in groups:
            if dist(g["C"], rc["C"]) < 12.0 and adiff(g["h"], rc["h"]) < 30.0:
                g["ex"] += rc["ex"]
                g["keys"] += rc["keys"]
                break
        else:
            groups.append({"J": rc["J"], "C": rc["C"], "h": rc["h"], "ex": list(rc["ex"]), "keys": list(rc["keys"])})
    return groups, len(recs)


def compare_turns(loc, graph, groups, pseg):
    """(counts per class, list rows). One row per exit arm of each approach."""
    def police_oneway(p, heading):
        """True: a police one-way runs against `heading` at p; False: with it; None: none there."""
        best = None
        for a, b, _ in pseg:
            d, _, _ = seg_proj(p, a, b)
            da = adiff(bearing(a, b), heading)
            if d <= 9.0 and min(da, 180.0 - da) <= 30.0 and (best is None or d < best[0]):
                best = (d, da > 90.0)
        return None if best is None else best[1]

    tot, out = Counter(), []
    for g in groups:
        place, centre = g["J"], g["C"]
        lat, lon = loc.ll(centre)
        base = [f"{lat:.6f}", f"{lon:.6f}", " ".join(g["keys"])]
        e0 = graph.approach_edge(place, g["h"])
        if e0 is None:
            tot["approach: no OSM road"] += 1
            out.append(base + ["", "", f"{g['h']:.0f}", "", "", "", "", "", "", "", "no OSM approach"])
            continue
        w0, legal0 = graph.E[e0]
        if not legal0:
            tot["approach: OSM says wrong-way"] += 1
        radius = min(45.0, max([12.0] + [dist(centre, e) + 2.0 for e in g["ex"]]))
        back = bearing(centre, place)
        police = [bearing(centre, e) for e in g["ex"]]
        phys, oneway, full = (graph.exits(e0, centre, radius, dist(place, centre), m)
                              for m in ("phys", "oneway", "full"))
        arms = []
        for b, w, p, hd in sorted(phys, key=lambda x: x[0]):
            if adiff(b, back) <= BACK:
                continue
            for a in arms:
                if adiff(a["b"], b) <= ARM_MERGE:
                    a["minor"] &= w["tags"]["highway"] in MINOR
                    break
            else:
                arms.append({"b": b, "minor": w["tags"]["highway"] in MINOR, "p": p, "hd": hd, "w": w})
        used = set()
        head = base + [w0["id"], w0["tags"]["highway"], f"{g['h']:.0f}"]
        for a in arms:
            pol = any(adiff(a["b"], x) <= ARM_MATCH for x in police)
            used |= {i for i, x in enumerate(police) if adiff(a["b"], x) <= ARM_MATCH}
            o1 = any(adiff(a["b"], e[0]) <= ARM_MERGE for e in oneway)
            o2 = any(adiff(a["b"], e[0]) <= ARM_MERGE for e in full)
            against = police_oneway(a["p"], a["hd"])
            if pol and not a["minor"] and against:
                tot["(check) police allow an exit that is a police one-way against"] += 1
            by = "" if o2 else "one-way" if not o1 else "relation"
            if a["minor"]:
                c = "minor arm"
            elif pol and o2:
                c = "both allow"
            elif pol:
                c = "police allow / OSM bans"
            elif o2:
                c = "police ban / OSM allows"
            else:
                c = "both ban"
            label = c
            if c == "police ban / OSM allows":
                label += ": " + ("exit is a police one-way that OSM lacks" if against
                                 else "exit is a police one-way the same way" if against is False
                                 else "no police one-way on the exit")
            elif c in ("both ban", "police allow / OSM bans"):
                label += f" (OSM by {by})"
            tot[label] += 1
            out.append(head + [f"{a['b']:.0f}", a["w"]["id"], a["w"]["tags"]["highway"], "allow" if pol else "ban",
                               "allow" if o2 else "ban", by,
                               "" if against is None else "against" if against else "along", c])
        for i, x in enumerate(police):
            if i not in used and adiff(x, back) > BACK:
                tot["police exit with no OSM arm"] += 1
                out.append(head + [f"{x:.0f}", "", "", "allow", "", "", "", "no OSM arm"])
        tot["approaches compared"] += 1
    return tot, out


TURN_HEAD = ["lat", "lon", "police_keys", "approach_way", "approach_highway", "heading", "exit_bearing", "exit_way",
             "exit_highway", "police", "osm", "osm_ban_by", "police_oneway_on_exit", "class"]
ONEWAY_HEAD = ["way", "highway", "name", "oneway_tag", "group", "agree_m", "opposite_m", "police_only_m",
               "osm_only_m", "lat", "lon", "police_keys"]


# ---------------------------------------------------------------------------------------------------- commands
def police_file(name, path=None):
    if path:
        return path
    found = sorted(glob.glob(os.path.join(POLICE_DIR, f"{name}_[0-9][0-9][0-9][0-9][0-9][0-9].csv")))
    if not found:
        sys.exit(f"no data/police/{name}_<YYYYMM>.csv: run `extract` first")
    return found[-1]


def setup(a):
    loc = Local(OSM_BOXES[a.name])
    path = police_file(a.name, a.police)
    _, rows = read_police(path)
    nodes, ways = load_osm(a.osm or os.path.join(OSM_DIR, f"{a.name}.json"), loc)
    if a.shift == "auto":
        shift, n = estimate_shift(rows, loc, nodes, ways)
        print(f"police -> OSM shift: east {shift[0]:+.1f} m, north {shift[1]:+.1f} m ({n} samples)")
    else:
        shift = tuple(float(v) for v in a.shift.split(","))
    return loc, path, rows, nodes, ways, shift


def cmd_extract(a):
    box = OSM_BOXES[a.name]
    codes = set(TURN_CODES + LANE_CODES)
    head, rows, month = zip_rows(a.zip)
    keep = [r for r in rows if len(r) > C_LANE_DIRS and r[C_CODE] in codes and touches(r[C_GEO], box)]
    names = defaultdict(Counter)              # a code has several prefectural names: show the commonest
    for r in keep:
        names[r[C_CODE]][r[C_NAME]] += 1
    write_csv(a.out or os.path.join(POLICE_DIR, f"{a.name}_{month}.csv"), head, keep)
    for c, n in sorted(Counter(r[C_CODE] for r in keep).items(), key=lambda kv: int(kv[0])):
        print(f"  code {c:>3} {names[c].most_common(1)[0][0]}: {n}")


def cmd_lanes(a):
    codes = set(TURN_CODES + LANE_CODES + OTHER_CODES)
    head, rows, month = zip_rows(a.zip)
    total, lanes, dirs, names = Counter(), Counter(), Counter(), defaultdict(Counter)
    box = {n: Counter() for n in a.names}
    box_lanes = {n: Counter() for n in a.names}
    n_rows = 0
    for r in rows:
        if len(r) <= C_LANE_DIRS:
            continue
        n_rows += 1
        c = r[C_CODE]
        total[c] += 1
        names[c][r[C_NAME]] += 1
        lanes[c] += bool(r[C_NLANES].strip())
        dirs[c] += bool(r[C_LANE_DIRS].strip())
        if c in codes:
            for n in a.names:
                if touches(r[C_GEO], OSM_BOXES[n]):
                    box[n][c] += 1
                    box_lanes[n][c] += bool(r[C_NLANES].strip())
    print(f"{os.path.basename(a.zip)} ({month}): {n_rows} records, 車両通行帯数 filled in {sum(lanes.values())}, "
          f"進行方向別通行区分 (the per-lane directions) filled in {sum(dirs.values())}")
    print(f"{'code':>4}  {'name':<24} {'records':>8} {'lanes':>6} {'dirs':>5}  " +
          "  ".join(f"{n} (with lanes)" for n in a.names))
    for c in sorted(total, key=lambda x: int(x) if x.isdigit() else 999):
        if c in codes or lanes[c] or dirs[c]:
            print(f"{c:>4}  {names[c].most_common(1)[0][0][:24]:<24} {total[c]:8d} {lanes[c]:6d} {dirs[c]:5d}  " +
                  "  ".join(f"{box[n][c]:5d} ({box_lanes[n][c]})" for n in a.names))


def cmd_compare(a):
    loc, path, rows, nodes, ways, shift = setup(a)
    print(f"police: {os.path.relpath(path, ROOT)}   one-way records {sum(r[C_CODE] == ONEWAY for r in rows)}, "
          f"turn records {sum(r[C_CODE] == TURN for r in rows)}")
    pseg = oneway_segments(rows, loc, shift)

    total, per_way, cover = compare_oneway(loc, nodes, ways, pseg)
    cols = ["agree", "opposite", "osm_only", "police_only", "both_twoway"]
    print("\none-way, km inside the box (arterial: motorway .. secondary; minor: service, pedestrian, track)")
    print(f"{'':9}" + "".join(f"{c:>13}" for c in cols))
    for g in ("arterial", "local", "minor"):
        print(f"{g:9}" + "".join(f"{total[(g, c)] / 1000:13.2f}" for c in cols))
    print("police one-way length by the OSM road under it [km]:",
          {k: round(v / 1000, 2) for k, v in sorted(cover.items())})
    out = []
    for w, g, acc, keys in sorted(per_way, key=lambda x: -(x[2]["opposite"] + x[2]["police_only"] + x[2]["osm_only"])):
        mid = loc.ll(nodes[w["nodes"][len(w["nodes"]) // 2]])
        t = w["tags"]
        out.append([w["id"], t["highway"], t.get("name", ""), t.get("oneway", ""), g] +
                   [f"{acc[c]:.0f}" for c in ("agree", "opposite", "police_only", "osm_only")] +
                   [f"{mid[0]:.6f}", f"{mid[1]:.6f}", " ".join(keys)])
    write_csv(os.path.join(a.out, f"{a.name}_oneway_diff.csv"), ONEWAY_HEAD, out)

    rel_path = a.restrictions or os.path.join(OSM_DIR, f"{a.name}_restrictions.json")
    relations = json.load(open(rel_path, encoding="utf-8"))["elements"] if os.path.exists(rel_path) else []
    graph = Graph(nodes, ways, relations)
    groups, n_recs = turn_records(rows, loc, shift, straight=not a.listed_only)
    tot, out = compare_turns(loc, graph, groups, pseg)
    print(f"\nturns: {len(groups)} approaches from {n_recs} records with allowed directions "
          f"({'listed exits only' if a.listed_only else 'several points = turn arrow + straight ahead'})")
    for k, v in sorted(tot.items()):
        print(f"  {v:4d}  {k}")
    order = {"police ban / OSM allows": 0, "police allow / OSM bans": 1, "no OSM arm": 2, "no OSM approach": 3}
    out.sort(key=lambda r: (order.get(r[-1], 9), r[-1], r[0], r[1]))
    write_csv(os.path.join(a.out, f"{a.name}_turn_diff.csv"), TURN_HEAD, out)

    print(f"\nOSM restriction relations ({len(relations)}) and the nearest police approach:")
    for r in relations:
        m = {x["role"]: x for x in r["members"]}
        kind = r.get("tags", {}).get("restriction", "?")
        via = m.get("via")
        if via is None or via["type"] != "node" or via["ref"] not in nodes:
            print(f"  {kind:16} via is not a node of the extract")
            continue
        v = nodes[via["ref"]]
        g = min(groups, key=lambda g: dist(g["C"], v)) if groups else None
        fw, tw = (ways.get(m[k]["ref"]) if k in m else None for k in ("from", "to"))
        label = lambda w: "?" if w is None else w["tags"].get("name", w["tags"]["highway"])
        d = dist(g["C"], v) if g else float("inf")
        near = f"{d:.0f} m away" + (f", heading {g['h']:.0f}, exits "
                                    f"{[round(bearing(g['C'], e)) for e in g['ex']]}" if d < 40.0 else "")
        print(f"  {kind:16} at {loc.ll(v)[0]:.5f},{loc.ll(v)[1]:.5f} from {label(fw)} to {label(tw)} | {near}")


def cmd_look(a):
    loc, _, rows, nodes, ways, shift = setup(a)
    q = loc.xy(a.at[1], a.at[0])
    arms = defaultdict(list)
    degree = Counter()
    for w in ways.values():
        ns = w["nodes"]
        for i, n in enumerate(ns):
            degree[n] += 1 if i in (0, len(ns) - 1) else 2
            if i > 0:
                arms[n].append((ns[i - 1], w, -1))
            if i < len(ns) - 1:
                arms[n].append((ns[i + 1], w, +1))
    n0 = min((n for n, k in degree.items() if k >= 3), key=lambda n: dist(nodes[n], q))
    c = nodes[n0]
    rel = lambda p: f"{dist(c, p):.0f}m@{bearing(c, p):.0f}"
    print(f"OSM junction node {n0} at {loc.ll(c)[0]:.5f},{loc.ll(c)[1]:.5f} ({dist(c, q):.0f} m from --at); "
          "points below are distance@bearing from it")
    for m, w, sign in sorted(arms[n0], key=lambda x: bearing(c, nodes[x[0]])):
        way = "two-way" if w["ow"] == 0 else "one-way out of the junction" if w["ow"] == sign \
            else "one-way into the junction"
        print(f"   arm {bearing(c, nodes[m]):3.0f}  way {w['id']} {w['tags']['highway']} {w['tags'].get('name', '')}  {way}")
    for r in rows:
        p = loc.pts(r[C_GEO], shift)
        if not p or min(dist(x, c) for x in p) > a.radius:
            continue
        if r[C_CODE] == TURN:
            print(f"  [12 turn] place {rel(p[0])}  entry {[rel(x) for x in loc.pts(r[C_ENTRY], shift)]}  "
                  f"allowed {[rel(x) for x in loc.pts(r[C_ALLOWED], shift)]}  key {r[C_KEY]} decided {r[C_DECIDED][:10]}")
        elif r[C_CODE] == ONEWAY:
            if r[C_ORDER].strip() == "1":
                p = p[::-1]
            near = [x for x in p if dist(x, c) <= a.radius + 40.0]
            print(f"  [11 one-way] traffic runs {' -> '.join(rel(x) for x in near)}  ({r[C_LENGTH]} m) key {r[C_KEY]}")
        else:
            print(f"  [{r[C_CODE]} {r[C_NAME]}] {[rel(x) for x in p][:6]}  lanes {r[C_NLANES] or '-'}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract", help="the rows of a JARTIC ZIP that touch a town's box -> data/police/")
    p.add_argument("--zip", required=True, help="typeD_<prefecture>.zip from JARTIC's open data page")
    p.add_argument("--name", required=True, choices=sorted(OSM_BOXES))
    p.add_argument("--out", default=None, help="default data/police/<name>_<YYYYMM>.csv")
    p.set_defaults(func=cmd_extract)
    p = sub.add_parser("lanes", help="count the lane regulations of a JARTIC ZIP, whole and per box")
    p.add_argument("--zip", required=True)
    p.add_argument("--names", nargs="+", default=[], choices=sorted(OSM_BOXES))
    p.set_defaults(func=cmd_lanes)
    for name, func, text in (("compare", cmd_compare, "one-way streets and turn restrictions against OSM"),
                             ("look", cmd_look, "the police records and OSM arms around one junction")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--name", required=True, choices=sorted(OSM_BOXES))
        p.add_argument("--police", default=None, help="default: the newest data/police/<name>_<YYYYMM>.csv")
        p.add_argument("--osm", default=None, help="default data/osm/<name>.json")
        p.add_argument("--shift", default="auto", help='"auto" or "east,north" metres added to the police points')
        p.set_defaults(func=func)
        if name == "compare":
            p.add_argument("--restrictions", default=None, help="default data/osm/<name>_restrictions.json")
            p.add_argument("--out", default=POLICE_DIR)
            p.add_argument("--listed-only", action="store_true",
                           help="turn records of several points: count the listed exits only, not straight ahead")
        else:
            p.add_argument("--at", nargs=2, type=float, required=True, metavar=("LAT", "LON"))
            p.add_argument("--radius", type=float, default=30.0)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
