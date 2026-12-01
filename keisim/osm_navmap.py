"""The navigation map of a real town, built from its OpenStreetMap data apart from the world (navigation P1).

    from keisim.osm_navmap import OsmNavMap
    nav = OsmNavMap(town)                  # town: keisim.realworld.osm_town(...)
    nr = nav.plan(start, goal)             # planned on the map, then matched onto the town's lanes (nr.route)

The world (keisim/realworld.py road_graph) is OSM cleaned up into what KeiSim can drive. Junctions closer than ~21 m
are contracted, dead ends pruned, only the largest strongly connected part kept, the two carriageways of a road
folded into one, and sharp arms dropped. This map keeps OSM as it is:

- every way of the classes the town was built from (realworld.road_kind with the town's drop_kinds), cut at the
  nodes that ways share;
- one-way roads one way, also in the towns whose world left them out (realworld.TWO_WAY_TOWNS);
- OSM's own node positions, `maxspeed` where tagged, the traffic_signals and 止まれ (highway=stop) nodes;
- the turn restrictions (type=restriction relations, realworld.fetch_restrictions). The world has none.

So the map and the world disagree a little, the way a real map and the real street do: a junction a few metres off,
a road on the map that the world does not have. Planning on it and following its routes on the world's lanes is
keisim/navmap.py RoadNavMap's.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

from .navigation import NavCost, TownNavMap
from .navmap import BAN_AHEAD, HEAD_PROBE, MAX_EVENTS, SNAP_HEADING_W, MapEdge, MapRoute, RoadNavMap  # noqa: F401
from .realworld import EDGE_MARGIN, SIGNAL_RADIUS, oneway_of, road_kind
from .roadnet import RoadSpec

STOP_RADIUS = 25.0        # m: a highway=stop node this close before a junction, on the arc into it: its 止まれ


def maxspeed_of(tags):
    """m/s of an OSM `maxspeed` tag ("40", "40 km/h", "25 mph"), or None."""
    v = str(tags.get("maxspeed", "")).strip()
    try:
        num = float(v.split()[0])
    except (ValueError, IndexError):
        return None
    if "mph" in v:
        num *= 1.609344
    return num / 3.6 if num > 0 else None


class OsmNavMap(RoadNavMap):
    """The OSM navigation map of a real town (see the module docstring). osm, restrictions: Overpass JSON (default:
    the town's cache, data/osm/<name>.json, and data/osm/<name>_restrictions.json if it is there). drop_kinds: OSM
    classes to leave out (default: those the town left out)."""

    source = "osm"

    def __init__(self, town, osm=None, restrictions=None, drop_kinds=None, cost: NavCost | None = None,
                 world: TownNavMap | None = None):
        meta = getattr(town, "osm", None) or {}
        proj = getattr(town, "proj", None)
        if proj is None:
            raise ValueError("an OSM navigation map needs a town from keisim.realworld.osm_town")
        cache = meta.get("cache")
        if osm is None:
            if not cache:
                raise ValueError("no OSM data: pass osm= (the town was not built from a cached Overpass answer)")
            with open(cache) as f:
                osm = json.load(f)
        if restrictions is None and cache:
            rpath = cache[:-5] + "_restrictions.json" if cache.endswith(".json") else cache + "_restrictions.json"
            if os.path.exists(rpath):
                with open(rpath) as f:
                    restrictions = json.load(f)
        drop = tuple(meta.get("drop_kinds", ("primary",)) if drop_kinds is None else drop_kinds)
        edges, node_xy, signals = self._edges(town, osm, proj, meta.get("bbox"), drop)
        super().__init__(town, edges, node_xy, signals, cost=cost, world=world)
        self._read_restrictions(restrictions or {})

    # ------------------------------------------------------------------ the map
    @staticmethod
    def _edges(town, osm, proj, bbox, drop):
        nodes = {el["id"]: el for el in osm["elements"] if el["type"] == "node"}
        ways = [el for el in osm["elements"] if el["type"] == "way"
                and road_kind(el.get("tags", {}), drop, oneway=True) and all(i in nodes for i in el["nodes"])]
        use = defaultdict(int)
        for wy in ways:
            for nid in wy["nodes"]:
                use[nid] += 1
        lim = None
        if bbox:
            s, w, n, e = bbox
            lo, hi = proj.xy(s, w) - EDGE_MARGIN, proj.xy(n, e) + EDGE_MARGIN
            lim = (lo, hi)
        cfg = town.cfg
        stops = {i for i, el in nodes.items() if el.get("tags", {}).get("highway") == "stop"}

        def stop_before_end(pts, nids):
            along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
            return any(nid in stops and along[-1] - along[j] <= STOP_RADIUS for j, nid in enumerate(nids[:-1]))

        node_xy, edges = {}, []
        for wy in ways:
            tags = wy["tags"]
            kind = road_kind(tags, drop, oneway=True)
            d = oneway_of(tags)
            ids = wy["nodes"][::-1] if d < 0 else wy["nodes"]
            cut = [0] + [i for i in range(1, len(ids) - 1) if use[ids[i]] > 1] + [len(ids) - 1]
            v = maxspeed_of(tags) or RoadSpec.of_kind(kind, cfg, bool(d)).speed_limit
            for k in range(len(cut) - 1):
                seg = ids[cut[k]:cut[k + 1] + 1]
                if len(seg) < 2 or seg[0] == seg[-1]:
                    continue
                pts = proj.xy([nodes[i]["lat"] for i in seg], [nodes[i]["lon"] for i in seg])
                if lim is not None and any(not (np.all(lim[0] <= p) and np.all(p <= lim[1])) for p in (pts[0], pts[-1])):
                    continue
                for nid, p in ((seg[0], pts[0]), (seg[-1], pts[-1])):
                    node_xy[nid] = (float(p[0]), float(p[1]))
                edges.append(MapEdge(seg[0], seg[-1], pts, kind, wy["id"], d != 0, float(v),
                                     stop_before_end(pts, seg), stop_before_end(pts[::-1], seg[::-1])))
        sig = np.array([proj.xy(el["lat"], el["lon"]) for el in nodes.values()
                        if el.get("tags", {}).get("highway") == "traffic_signals"]).reshape(-1, 2)
        signals = {n for n, xy in node_xy.items() if len(sig)
                   and float(np.min(np.hypot(*(sig - np.asarray(xy)).T))) <= SIGNAL_RADIUS}
        return edges, node_xy, signals

    def _read_restrictions(self, data):
        ways = set(self.arc_way)
        for rel in data.get("elements", []):
            tags = rel.get("tags", {}) if rel.get("type") == "relation" else {}
            if tags.get("type") != "restriction":
                continue
            val = tags.get("restriction:motorcar") or tags.get("restriction")
            if not val or "motorcar" in str(tags.get("except", "")):
                self.skipped["not for cars"] += 1
                continue
            mem = rel.get("members", [])
            fr = [m["ref"] for m in mem if m["role"] == "from" and m["type"] == "way"]
            to = [m["ref"] for m in mem if m["role"] == "to" and m["type"] == "way"]
            via = [m for m in mem if m["role"] == "via"]
            if len(fr) != 1 or len(to) != 1 or len(via) != 1:
                self.skipped["incomplete"] += 1
                continue
            if via[0]["type"] != "node":
                self.skipped["via a way"] += 1
                continue
            n, fr, to = via[0]["ref"], fr[0], to[0]
            if fr not in ways or to not in ways or n not in self.out:
                self.skipped["not on the map"] += 1
                continue
            if val.startswith("no_") and fr != to:
                self.no_turn.add((fr, n, to))
            elif val.startswith("only_"):
                self.only_turn[(fr, n)].add(to)
            else:
                self.skipped["other"] += 1
                continue
            self.restrictions.append({"id": rel.get("id"), "restriction": val, "from": fr, "via": n, "to": to})
