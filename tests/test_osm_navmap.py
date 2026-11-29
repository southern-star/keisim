"""The OSM navigation map and following its routes on a town's lanes (keisim/osm_navmap.py, navigation P1), and
rerouting (KeiEnv.reset reroute=True). Run: python -m pytest tests/test_osm_navmap.py -q"""
import copy
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from keisim.config import EnvConfig, town_config  # noqa: E402
from keisim.env import KeiEnv  # noqa: E402
from keisim.navigation import LanePos, nav_map_of, nav_route  # noqa: E402
from keisim.osm_navmap import OsmNavMap  # noqa: E402
from keisim.realworld import OSM_BOXES, Projection, osm_town  # noqa: E402
from keisim.roadnet import Town  # noqa: E402
from test_realworld import BBOX, LAT0, LON0, mini_osm  # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), "data", "osm")


def _connected(town, route):
    lanes = town.lanes
    return all(b in lanes[a].succ or b in lanes[a].links for a, b in zip(route.lanes[:-1], route.lanes[1:]))


def _lane_at(town, xy, heading):
    """The road lane through xy running about `heading` (LanePos)."""
    return nav_map_of(town, "town").snap(xy, heading=heading)[0][1]


@pytest.fixture(scope="module")
def mini():
    osm = mini_osm()
    return osm_town(BBOX, osm=osm, name="mini"), osm


def test_the_map_keeps_what_the_world_drops(mini):
    town, osm = mini
    om = OsmNavMap(town, osm=osm)
    tn = nav_map_of(town, "town")
    # the dead-end stub south of grid (0, 0): on the map (both ways), not in the world
    assert len(om.snap((-90.0, -120.0), max_dist=3.0)) == 2
    assert not tn.snap((-90.0, -120.0), max_dist=6.0)
    # the one-way link along y = -140, driven east: one arc, heading east
    near = om.snap((45.0, -140.0), max_dist=3.0)
    assert len(near) == 1 and abs(float(om.arc_poly[near[0][1]].heading(near[0][2]))) < 0.1
    # the service road is not a road the town's classes have; the centre junction has its signals
    assert not om.snap((-120.0, 0.0), max_dist=5.0)
    centre = min(om.node_xy, key=lambda n: np.hypot(*om.node_xy[n]))
    assert centre in om.signals and om.deg[centre] == 4


def test_routes_on_the_map_are_followed_on_the_lanes(mini):
    town, osm = mini
    om = OsmNavMap(town, osm=osm)
    rng = np.random.default_rng(5)
    lanes = town.lanes
    cands = [l for l in town.road_lanes if lanes[l].length > 30.0]
    n = 0
    for _ in range(30):
        lid = cands[rng.integers(len(cands))]
        gl = cands[rng.integers(len(cands))]
        goal = tuple(lanes[gl].poly.interp(float(rng.uniform(5.0, lanes[gl].length - 5.0))))
        nr = om.plan(LanePos(int(lid), 5.0), goal)
        assert nr is not None and nr.source == "osm"
        r = nr.route
        assert _connected(town, r) and r.poly.length > r.s_end + 5.0
        assert np.hypot(*(r.poly.interp(r.s_end) - np.asarray(goal))) < 8.0
        # the lanes driven run along the map's route
        P = nr.map_routes[-1].path
        for p in r.poly.interp(np.linspace(r.s_start, r.s_end, 12))[-4:]:
            u, _ = P.project(p)
            assert np.hypot(*(P.interp(u) - p)) < 12.0
        n += 1
    assert n == 30


def _restriction(om, kind, frm, via, to):
    return {"elements": [{"type": "relation", "id": 1, "tags": {"type": "restriction", "restriction": kind},
                          "members": [{"type": "way", "ref": frm, "role": "from"},
                                      {"type": "node", "ref": via, "role": "via"},
                                      {"type": "way", "ref": to, "role": "to"}]}]}


def test_turn_restrictions_change_the_route(mini):
    town, osm = mini
    om = OsmNavMap(town, osm=osm)
    centre = min(om.node_xy, key=lambda n: np.hypot(*om.node_xy[n]))
    a_in = next(a for a in range(om.n_arcs) if om.arc_to[a] == centre and om.node_xy[om.arc_from[a]][0] < -50)
    b_north = next(b for b in om.out[centre] if om.node_xy[om.arc_to[b]][1] > 50)
    start = _lane_at(town, (-60.0, 2.0), 0.0)             # on the tertiary street west of the centre, heading east
    goal = (2.0, 60.0)                                     # on the road north of the centre
    turns = lambda nr: {(om.arc_way[a], n, om.arc_way[b]) for a, n, b, _, _ in nr.map_routes[-1].turns}   # noqa: E731
    free = om.plan(start, goal)
    left = (om.arc_way[a_in], centre, om.arc_way[b_north])
    assert left in turns(free) and om.turn_of(a_in, b_north) == "left"
    for kind, rel in (("no_left_turn", left), ("only_straight_on", (left[0], centre, left[0]))):
        om2 = OsmNavMap(town, osm=osm, restrictions=_restriction(om, kind, *rel))
        assert len(om2.restrictions) == 1
        nr = om2.plan(start, goal)
        assert nr is not None and left not in turns(nr) and nr.length > free.length + 50.0
        # the world's route does not take the left turn at the centre either
        J = min(town.junctions, key=lambda J: np.hypot(*J.pos)).id
        assert all(j["turn"] != "left" for j in nr.route.junctions if j["junction"] == J and j["s_in"] < nr.route.s_end)


def test_a_road_the_world_does_not_have_is_planned_around(mini):
    town, osm = mini
    osm2 = copy.deepcopy(osm)
    proj = Projection(LAT0, LON0)
    lat, lon = proj.latlon(-45.0, 45.0)
    ids = {(round(x), round(y)): el["id"] for el in osm2["elements"] if el["type"] == "node"
           for x, y in [proj.xy(el["lat"], el["lon"])]}
    osm2["elements"].append({"type": "node", "id": 9999, "lat": float(lat), "lon": float(lon)})
    osm2["elements"].append({"type": "way", "id": 9999, "nodes": [ids[(-90, 0)], 9999, ids[(0, 90)]],
                             "tags": {"highway": "tertiary", "maxspeed": "60"}})   # a fast diagonal only the map has
    om = OsmNavMap(town, osm=osm2)
    start = _lane_at(town, (-90.0, -60.0), math.pi / 2)    # northbound on x = -90, before grid (0, 1)
    goal = (2.0, 60.0)                                      # on the x = 0 road, south of grid (1, 2)
    p = town.lanes[start.lane].poly.interp(start.s)
    first = om.plan_map((p[0], p[1], math.pi / 2), goal)
    assert any(om.arc_way[b] == 9999 for _, _, b, _, _ in first.turns)          # the map takes its diagonal
    nr = om.plan(start, goal)
    assert nr is not None and nr.events and nr.events[0]["kind"] in ("junction", "road")
    assert all(om.arc_way[b] != 9999 for _, _, b, _, _ in nr.map_routes[-1].turns)
    r = nr.route
    assert _connected(town, r) and np.hypot(*(r.poly.interp(r.s_end) - np.asarray(goal))) < 8.0


@pytest.fixture(scope="module")
def nishioi():
    return osm_town(OSM_BOXES["osm_nishioi"], cache=os.path.join(DATA, "osm_nishioi.json"), name="osm_nishioi")


def test_real_town_map(nishioi):
    town = nishioi
    om = nav_map_of(town, "osm")
    rep = om.report()
    assert rep["junctions"] > 150 and rep["stop_arcs"] > 0
    # the cached restrictions are read (all 9 of Nishioi's are on roads the town's classes leave out, or incomplete)
    assert sum(rep["restrictions_skipped"].values()) + rep["restrictions"] == 9
    rng = np.random.default_rng(3)
    events = 0
    for _ in range(12):
        nr = nav_route(town, rng, 700.0, nav=om)
        assert nr is not None and _connected(town, nr.route)
        assert np.hypot(*(np.asarray(nr.goal_xy) - nr.route.poly.interp(nr.route.s_end))) < 1e-6
        events += len(nr.events)
        for e in nr.events:
            assert e["kind"] in ("junction", "road", "dead_end") and "ban" in e
    assert events > 0           # Nishioi's town has about 60 % of the map's roads: some routes meet a missing one


def _env(town, **kw):
    cfg = EnvConfig(town=town.cfg, render_rgb=False, render_seg=False)
    cfg.traffic.max_vehicles = 0
    cfg.traffic.max_peds = 0
    env = KeiEnv(cfg)
    env.reset(town, episode_seed=3, route_length=600, render=False, via_nav=True, **kw)
    return env


def _wrong_turn(env):
    """Put the car on a road lane off its route, heading along it (as if it had taken another exit)."""
    town = env.world.town
    on = set(env.route.lanes)
    e = env.world.ego
    lid = min((l for l in town.road_lanes if l not in on and town.lanes[l].length > 80.0),
              key=lambda l: np.hypot(*(town.lanes[l].poly.interp(20.0) - e.xy)))
    L = town.lanes[lid]
    e.x, e.y = (float(v) for v in L.poly.interp(20.0))
    e.yaw = float(L.poly.heading(20.0))
    return lid


def test_reroute_after_leaving_the_route():
    town = Town(1010, town_config("twophase"))
    env = _env(town, reroute=True)
    goal = env.nav.goal
    for _ in range(20):
        env.step(env.expert_action())
    lid = _wrong_turn(env)
    _, _, done, info = env.step(env.expert_action())
    assert not done and len(env.reroutes) == 1 and env.route.lanes[0] == lid
    assert env.nav0 is not env.nav and env.nav.goal == goal
    while not done:
        _, _, done, info = env.step(env.expert_action())
    assert info["status"] == "success" and info["RC"] == 1.0, info
    assert np.hypot(*(env.world.ego.xy - np.asarray(env.nav.goal_xy))) < 6.0
    # without reroute the same wrong turn ends the episode, as before
    env = _env(town)
    for _ in range(20):
        env.step(env.expert_action())
    _wrong_turn(env)
    _, _, done, info = env.step(env.expert_action())
    assert done and info["status"] == "route_deviation" and env.reroutes == []


def test_town_nav_map_routes_are_as_before():
    town = Town(1010, town_config("twophase"))
    env = KeiEnv(EnvConfig(town=town.cfg, render_rgb=False, render_seg=False))
    env.reset(town, episode_seed=11, route_length=700, render=False, via_nav=True)
    from keisim.navigation import TownNavMap
    nr = nav_route(town, np.random.default_rng(11), 700, nav=TownNavMap(town))
    assert list(env.route.lanes) == list(nr.route.lanes) and env.route.s_end == nr.route.s_end
    assert env.nav0 is env.nav and env.reroutes == []
