"""Routes to a destination (keisim/navigation.py; run: python -m pytest tests/test_navigation.py -q)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keisim.config import EnvConfig, town_config  # noqa: E402
from keisim.env import KeiEnv  # noqa: E402
from keisim.navigation import GOAL_SLACK, LanePos, TownNavMap, nav_route  # noqa: E402
from keisim.roadnet import Town  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "osm")


def _connected(town, route):
    lanes = town.lanes
    return all(b in lanes[a].succ or b in lanes[a].links for a, b in zip(route.lanes[:-1], route.lanes[1:]))


def test_routes_reach_the_destination():
    for style, seed in (("classic", 1000), ("twophase", 1010), ("ramps", 2001), ("bigjunction", 3000)):
        town = Town(seed, town_config(style))
        nav = TownNavMap(town)
        rng = np.random.default_rng(seed)
        for _ in range(8):
            gl = town.road_lanes[rng.integers(len(town.road_lanes))]
            goal = town.lanes[gl].poly.interp(float(rng.uniform(5, town.lanes[gl].length - 5)))
            lid = town.road_lanes[rng.integers(len(town.road_lanes))]
            nr = nav.plan(LanePos(int(lid), 5.0), tuple(goal))
            assert nr is not None, (style, seed)
            r = nr.route
            assert _connected(town, r)
            # the route ends on the road at the destination (on its lane, or on another lane of that road), and
            # its path goes on past it
            assert np.hypot(*(r.poly.interp(r.s_end) - goal)) < GOAL_SLACK, (style, nr.goal_xy, goal)
            assert r.poly.length > r.s_end + 5.0
            assert nr.maneuvers[-1].kind == "arrive"
            assert all(m.kind in ("left", "straight", "right") for m in nr.maneuvers[:-1])
            assert [m.s for m in nr.maneuvers] == sorted(m.s for m in nr.maneuvers)


def test_astar_finds_dijkstras_route():
    town = Town(1010, town_config("twophase"))
    nav = TownNavMap(town)
    rng = np.random.default_rng(1)
    for _ in range(10):
        a, b = (town.road_lanes[i] for i in rng.integers(len(town.road_lanes), size=2))
        goal = tuple(town.lanes[b].poly.interp(town.lanes[b].length / 2))
        x = nav.plan(LanePos(int(a), 3.0), goal)
        y = nav.plan(LanePos(int(a), 3.0), goal, heuristic=False)
        assert math.isclose(x.cost, y.cost, rel_tol=1e-9), (x.cost, y.cost)


def test_destination_on_the_start_lane():
    town = Town(1000)
    nav = TownNavMap(town)
    lid = max(town.road_lanes, key=lambda l: town.lanes[l].length)
    L = town.lanes[lid]
    # ahead: no junction on the way
    nr = nav.plan(LanePos(lid, 5.0), tuple(L.poly.interp(L.length - 10.0)))
    assert nr.route.lanes[0] == lid and len(nr.maneuvers) == 1
    assert abs(nr.length - (L.length - 15.0)) < GOAL_SLACK
    # behind: round the block and back (or to the oncoming lane of the same road)
    nr = nav.plan(LanePos(lid, L.length - 10.0), tuple(L.poly.interp(5.0)))
    assert nr is not None and len(nr.maneuvers) > 1 and _connected(town, nr.route)


def test_turns_cost_time():
    # a destination straight ahead across one junction: the route goes straight, not round the block
    town = Town(1010, town_config("twophase"))
    nav = TownNavMap(town)
    for lid in town.road_lanes:
        L = town.lanes[lid]
        conn = next((town.lanes[c] for c in L.succ if town.lanes[c].turn == "straight"), None)
        if conn is None or len(town.junctions[conn.junction].arms) < 4:
            continue
        N = town.lanes[conn.succ[0]]
        nr = nav.plan(LanePos(lid, 5.0), tuple(N.poly.interp(N.length / 2)))
        assert [m.kind for m in nr.maneuvers] == ["straight", "arrive"], [m.kind for m in nr.maneuvers]
        break
    else:
        raise AssertionError("no four-arm junction")
    # the far turn (right, in left-hand traffic) costs more than the near one
    assert nav._turn["right"] > nav._turn["left"] > nav._turn["straight"] == 0.0


def test_lane_changes_and_ramps():
    town = Town(2001, town_config("ramps"))
    nav = TownNavMap(town)
    rng = np.random.default_rng(5)
    changes = 0
    for _ in range(30):
        nr = nav_route(town, rng, 900.0, nav=nav)
        assert _connected(town, nr.route)
        changes += len(nr.route.changes)
    assert changes > 0
    # the left turn a ramp takes over: the route takes the ramp (the junction has no left-turn connector there)
    assert town.ramps
    for rp in town.ramps:
        C = town.lanes[rp["to"]]
        nr = nav.plan(LanePos(rp["from"], 3.0), tuple(C.poly.interp(C.length * 0.6)))
        assert rp["lane"] in nr.route.lanes and _connected(town, nr.route)
        assert [(m.kind, m.ramp) for m in nr.maneuvers] == [("left", True), ("arrive", False)]


def test_start_pose_snaps_to_the_lane_heading_its_way():
    town = Town(1000)
    nav = TownNavMap(town)
    lid = town.road_lanes[0]
    L = town.lanes[lid]
    p = L.poly.interp(20.0)
    h = float(L.poly.heading(20.0))
    (d, pos), = nav.snap(p, heading=h)
    assert pos.lane == lid and abs(pos.s - 20.0) < 0.5 and d < 0.1
    (d, pos), = nav.snap(p, heading=h + math.pi)        # the other way: the oncoming lane
    assert pos.lane != lid and town.lanes[pos.lane].road == L.road
    assert nav.snap((1e5, 1e5)) == []


def test_expert_drives_to_the_destination():
    town = Town(1010, town_config("twophase"))
    env = KeiEnv(EnvConfig(town=town.cfg, render_rgb=False, render_seg=False))
    env.reset(town, episode_seed=3, route_length=500, render=False, via_nav=True)
    assert env.nav is not None and env.route is env.nav.route
    done = False
    while not done:
        _, _, done, info = env.step(env.expert_action())
    assert info["status"] == "success" and info["DS"] > 0.99, info
    xy = env.world.ego.xy
    assert np.hypot(*(xy - np.asarray(env.nav.goal_xy))) < 6.0


def test_without_nav_the_routes_are_as_before():
    town = Town(1010, town_config("twophase"))
    env = KeiEnv(EnvConfig(town=town.cfg, render_rgb=False, render_seg=False))
    env.reset(town, episode_seed=7, route_length=600, render=False)
    a = (list(env.route.lanes), env.route.s_start, env.route.s_end, env.nav)
    from keisim.route import random_route
    r = random_route(town, np.random.default_rng(7), 600)
    assert a == (r.lanes, r.s_start, r.s_end, None)


def test_real_town_latlon():
    from keisim.realworld import OSM_BOXES, osm_town
    town = osm_town(OSM_BOXES["osm_sapporo"], cache=os.path.join(DATA, "osm_sapporo.json"), name="osm_sapporo")
    nav = TownNavMap(town)
    s, w, n, e = OSM_BOXES["osm_sapporo"]
    goal = nav.xy_of_latlon(s + 0.25 * (n - s), w + 0.75 * (e - w))
    lid = max(town.road_lanes, key=lambda l: town.lanes[l].length)
    nr = nav.plan(LanePos(lid, 3.0), goal)
    assert nr is not None and _connected(town, nr.route)
    d = nr.to_dict(proj=town.proj)
    lat, lon = d["goal_latlon"]
    assert s - 0.001 < lat < n + 0.001 and w - 0.001 < lon < e + 0.001
    assert len(d["path_latlon"]) == len(d["path"]) and d["maneuvers"][-1]["kind"] == "arrive"
    # back from lat / lon: the same metres
    x, y = nav.xy_of_latlon(lat, lon)
    assert abs(x - nr.goal_xy[0]) < 0.05 and abs(y - nr.goal_xy[1]) < 0.05
    try:
        TownNavMap(Town(1000)).xy_of_latlon(43.0, 141.0)
    except ValueError:
        pass
    else:
        raise AssertionError("a procedural town has no lat / lon")
