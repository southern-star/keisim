"""Road-level maps, errors put into them, and guidance from a map (keisim/navmap.py, keisim/guidance.py, navigation
P2). Run: python -m pytest tests/test_navmap.py -q"""
import math
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from keisim.config import CMD_STRAIGHT, EnvConfig, town_config  # noqa: E402
from keisim.env import KeiEnv  # noqa: E402
from keisim.guidance import MapGuidance, guidance_error, route_command  # noqa: E402
from keisim.navigation import NoRouteError, nav_map_of, trip_route  # noqa: E402
from keisim.navmap import MapError, RoadNavMap, ShiftField, _arc_succ, _giant_scc, perturbed  # noqa: E402
from keisim.realworld import osm_town  # noqa: E402
from keisim.roadnet import Town  # noqa: E402
from test_realworld import BBOX, mini_osm  # noqa: E402

LEN = 1200.0


@pytest.fixture(scope="module")
def towns():
    return [Town(s, town_config("twophase")) for s in (1010, 1013, 1016)]


@pytest.fixture(scope="module")
def mini():
    return osm_town(BBOX, osm=mini_osm(), name="mini")


def _trips(town, m, n=6, seed=3000):
    return [trip_route(town, np.random.default_rng(seed + ep), LEN, nav=m) for ep in range(n)]


def _walk(nr, shift=None, step=2.0):
    """Along the world route (no driving): (target point distance, angle, command differs) of the map's guidance."""
    g, r, out = MapGuidance(nr, shift), nr.route, []
    for s in np.arange(r.s_start, r.s_end, step):
        xy = r.poly.interp(s)
        g.update(xy, s)
        out.append((*guidance_error(g.target_point_world(), r.target_point_world(s), xy),
                    g.command() != route_command(r, s)))
    return np.array(out, float)


def _roads(town, route, upto=None):
    lanes = town.lanes
    k_end = route.lane_index_at(route.s_end) if upto is None else upto
    return [lanes[lid].road for lid in route.lanes[:k_end + 1] if lanes[lid].kind == "road"]


def test_the_road_map_is_the_towns_roads(towns):
    same = n = 0
    for town in towns:
        m = nav_map_of(town, "road")
        rep = m.report()
        assert rep["junctions"] == sum(len(J.arms) >= 3 for J in town.junctions)
        assert rep["signals"] == sum(J.signalized and len(J.arms) >= 3 for J in town.junctions)
        assert len(m.edges) == sum(bool(r.lanes_ab or r.lanes_ba) for r in town.roads)
        for trip, nr, mt in _trips(town, m):
            assert mt is m and nr is not None and nr.source == "road" and not nr.events
            assert nr.map_switch == [pytest.approx(nr.route.s_start)]
            assert float(np.hypot(*(np.asarray(nr.goal_xy) - trip.goal))) < 10.0
            assert nr.length <= 1.5 * trip.length
            n += 1
            same += _roads(town, nr.route) == _roads(town, trip.route)
    assert same >= 0.8 * n                     # the same roads as on the town's own lanes (a near-tie may differ)


def test_guidance_from_the_clean_map_is_the_worlds_on_the_middle_of_the_road(towns):
    for town in towns:
        m = nav_map_of(town, "road")
        half = town.cfg.lane_width / 2.0 if hasattr(town.cfg, "lane_width") else 1.75
        for _, nr, _ in _trips(town, m, n=3):
            g = _walk(nr)
            assert not g[:, 2].any()                              # every command the world's
            assert g[:, 0].max() <= half + 0.3                    # the target point half a lane off (the road's middle)


def test_map_errors_parse_and_are_the_same_for_a_seed(towns):
    e = MapError.parse("drop=0.1, shift=5")
    assert (e.shift, e.drop, e.oneway) == (5.0, 0.1, 0.0) and str(e) == "shift=5,drop=0.1"
    assert MapError.parse("").none and MapError.parse("none").none and str(MapError()) == "none"
    for bad in ("drop=2", "spin=1", "drop"):
        with pytest.raises(ValueError):
            MapError.parse(bad)
    town = towns[0]
    m = nav_map_of(town, "road")
    a, b = perturbed(m, "drop=0.2,oneway=0.2", seed=1), perturbed(m, "drop=0.2,oneway=0.2", seed=1)
    assert a.changed == b.changed and a.errors_made == b.errors_made
    assert [(e.a, e.b, e.oneway) for e in a.edges] == [(e.a, e.b, e.oneway) for e in b.edges]
    assert nav_map_of(town, "road", "drop=0.2,oneway=0.2", 1) is nav_map_of(town, "road", "oneway=0.2,drop=0.2", 1)
    assert nav_map_of(town, "road", "") is m
    with pytest.raises(ValueError):
        nav_map_of(town, "town", "drop=0.1")


def test_a_larger_share_has_the_errors_of_a_smaller_one_and_never_cuts_the_map(towns):
    for town in towns:
        m = nav_map_of(town, "road")
        giant0 = _giant_scc(m.edges)
        maps = []
        for kind in ("drop", "oneway"):
            prev = set()
            for share in (0.05, 0.1, 0.2, 0.4):
                p = perturbed(m, MapError(**{kind: share}))
                assert prev <= p.changed
                prev = p.changed
                maps.append(p)
        maps.append(perturbed(m, MapError(drop=0.2, oneway=0.2, shift=5)))
        for p in maps:
            made = p.errors_made
            assert made["dropped"] + made["oneway_wrong"] == len(p.changed)
            assert len(p.edges) == len(m.edges) - made["dropped"]
            # every road of the clean map's strongly connected part, still on the map, can be driven to and from
            k_of = {}
            for k, e in enumerate(m.edges):
                k_of[e.way] = k
            es = [None] * len(m.edges)
            for e in p.edges:
                es[k_of[e.way]] = e
            live = set(_arc_succ(es))
            assert giant0 & live <= _giant_scc(es)


def test_the_shift_field_is_smooth_and_of_its_rms():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-2000.0, 2000.0, (4000, 2))
    rms = [float(np.sqrt((ShiftField(5.0, 300.0, np.random.default_rng(s))(pts) ** 2).sum(1).mean())) for s in range(40)]
    assert 4.0 < float(np.sqrt(np.mean(np.square(rms)))) < 6.0
    f2, f5 = ShiftField(2.0, 300.0, np.random.default_rng(7)), ShiftField(5.0, 300.0, np.random.default_rng(7))
    assert np.allclose(f2(pts) * 2.5, f5(pts))                 # the same field at any rms
    step = np.hypot(*(f5(pts + [10.0, 0.0]) - f5(pts)).T)
    assert step.max() < 2.0                                   # about 300 m across: little change over 10 m


def test_missing_roads_are_planned_around_and_their_junctions_go_unannounced(towns):
    wrong = 0.0
    for town in towns:
        m = nav_map_of(town, "road", "drop=0.2")
        for trip, nr, mt in _trips(town, m):
            assert nr is not None                             # the trip's start and destination roads are kept
            on_map = {e.way for e in mt.edges}
            r = nr.route
            k_goal = r.lane_index_at(r.s_end)
            assert set(_roads(town, r, k_goal)) <= on_map     # the world route keeps to the roads the map has
            wrong += _walk(nr)[:, 2].sum()
    assert wrong > 0          # a junction the map does not know: the command for the next one comes early


def test_wrong_one_ways_shift_and_the_world_finds_a_one_way_the_map_has_two_way(towns, mini):
    town = towns[0]
    m, p = nav_map_of(town, "road"), nav_map_of(town, "road", "oneway=0.3")
    assert p.errors_made["oneway_wrong"] > 0
    for _, nr, mt in _trips(town, p):
        assert nr is not None
        for a, s0, s1 in nr.map_routes[0].pieces:                # the map's route keeps to its one-ways
            e = mt.edges[mt.arc_edge[a]]
            assert not e.oneway or mt.arc_from[a] == e.a
    # the small town's one-way link around its south-east corner, two-way on a map
    w = nav_map_of(mini, "road")
    assert w.report()["oneway_edges"] > 0
    bad = RoadNavMap(mini, [replace(e, oneway=False) if e.oneway else e for e in w.edges], w.node_xy, w.signals,
                     w.node_r, w.turn_label, world=w.world)
    start = nav_map_of(mini, "town").snap((90.0, -40.0), heading=-math.pi / 2)[0][1]   # south on the east road
    goal = (45.0, -140.0)                                       # on the link, driven west to east
    clean, nr = w.plan(start, goal), bad.plan(start, goal)
    assert clean is not None and not clean.events
    assert nr is not None and [e["kind"] for e in nr.events] == ["junction"]   # the link the wrong way: no lane
    assert nr.route.lanes == clean.route.lanes                  # then the same route as on the clean map
    assert len(nr.map_switch) == 2 and nr.map_switch[0] < nr.map_switch[1] < nr.route.s_end
    g, r, plans = MapGuidance(nr), nr.route, []
    for s in np.arange(r.s_start, r.s_end, 2.0):
        g.update(r.poly.interp(s), s)
        plans.append((g.i, g.command()))
    assert plans[0] == (0, CMD_STRAIGHT) and plans[-1][0] == 1   # straight on into it, until the car gets there


def test_shifted_maps_give_shifted_target_points(towns):
    town = towns[1]
    p = nav_map_of(town, "road", "shift=5")
    errs = []
    for _, nr, mt in _trips(town, p, n=4):
        assert mt is p and p.shift is not None
        g = _walk(nr, mt.shift)
        assert not g[:, 2].any()                              # the commands are not shifted
        errs.append(g[:, 0])
    e = np.concatenate(errs)
    assert 1.5 < float(np.median(e)) < 15.0


def test_env_guidance_from_the_map(towns):
    cfg = EnvConfig()
    cfg.town = town_config("twophase")
    cfg.render_rgb = cfg.render_seg = False
    env = KeiEnv(cfg)
    town = towns[0]
    kw = dict(town_seed=town, episode_seed=9990, route_length=LEN, render=False, via_nav=True)
    env.reset(**kw)
    plain = (env.nav.route.lanes[0], env.nav.route.s_start, env.nav.goal)
    assert env._guide is None and not env.guide_log
    obs = env.reset(**kw, nav_map="road", guide="map")
    assert (env.trip.route.lanes[0], env.trip.route.s_start, env.trip.goal) == plain   # the same trip on any map
    assert obs["command"] == env._guide.command()
    tp_map, tp_world = env.target_point_world(), env.route.target_point_world(env.s_ego)
    assert 0.5 < float(np.hypot(*(tp_map - tp_world))) < 3.0
    for _ in range(30):
        obs, _, done, _ = env.step(env.expert_action())
    assert len(env.guide_log) == 30 and not done
    env.reset(**kw, nav_map="road", map_error="shift=5", guide="map")
    assert env._guide.shift is env._nav_map.shift is not None
    with pytest.raises(ValueError):
        env.reset(**kw, guide="map")                             # the town's own lanes: no map route to guide by
    with pytest.raises(ValueError):
        env.reset(town_seed=town, episode_seed=1, render=False, nav_map="road", guide="map")   # no destination
    with pytest.raises(NoRouteError):
        env.reset(town_seed=town, episode_seed=1, render=False, goal=(1e5, 1e5), nav_map="road")
