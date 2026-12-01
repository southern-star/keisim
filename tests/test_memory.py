"""What the car remembers of a map from one drive to the next (keisim/memory.py, navigation P4b, docs/learned_map.md 5).
Run: python -m pytest tests/test_memory.py -q"""
import math
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from keisim.config import EnvConfig, town_config  # noqa: E402
from keisim.env import KeiEnv  # noqa: E402
from keisim.fusion import FusedGuidance, walk  # noqa: E402
from keisim.geometry import Polyline  # noqa: E402
from keisim.memory import LearnedNavMap, MapMemory, learn_drive, trip_start, world_makes  # noqa: E402
from keisim.navigation import nav_map_of, trip_route  # noqa: E402
from keisim.navmap import RoadNavMap  # noqa: E402
from keisim.realworld import osm_town  # noqa: E402
from keisim.roadnet import Town  # noqa: E402
from keisim.route import Route, random_route  # noqa: E402
from test_realworld import BBOX, mini_osm  # noqa: E402

LEN = 1200.0


@pytest.fixture(scope="module")
def town():
    return Town(1018, town_config("twophase"))


def _route_over(town, road_id):
    """A Route on the town's lanes that comes from another road, drives road road_id and goes on a little."""
    lane = next(lid for lid in town.road_lanes if town.lanes[lid].road == road_id)
    seq = [lane]
    while len(seq) < 4 and town.lanes[seq[0]].pred:
        seq.insert(0, town.lanes[seq[0]].pred[0])
    k = len(seq)
    while len(seq) < k + 3 and town.lanes[seq[-1]].succ:
        seq.append(town.lanes[seq[-1]].succ[0])
    return Route(town, seq, 0.0)


def test_memory_keeps_by_place_and_round_trips(tmp_path, town):
    mem = MapMemory("1018")
    mem.add_offset((10.0, 10.0), (2.0, 0.0), np.eye(2) * 1.0)
    mem.add_offset((12.0, 11.0), (4.0, 0.0), np.eye(2) * 1.0)     # the same 10 m cell: averaged
    mem.add_offset((50.0, 10.0), (1.0, 1.0), np.eye(2) * 4.0)
    assert len(mem.offsets) == 2 and mem.offsets[0][2] == pytest.approx(3.0, abs=1e-3) and mem.offsets[0][7] == 2
    mem.add_road([(0.0, 0.0), (30.0, 0.0)])
    mem.add_road([(1.0, 1.0), (29.0, 1.0)])                         # the same road, the same way
    mem.add_road([(30.0, 1.0), (0.0, 1.0)])                         # ... the other way
    assert len(mem.roads) == 1 and (mem.roads[0]["fwd"], mem.roads[0]["back"]) == (2, 1)
    m = nav_map_of(town, "road")
    ban = next((a, m.arc_to[a], b) for a in range(m.n_arcs) for b in m.out[m.arc_to[a]] if m.allowed(a, b))
    mem.add_ban(m, ban)
    mem.add_ban(m, ban)
    mem.add_junction(5.0, 5.0, 8.0, 1.0)
    mem.add_junction(7.0, 5.0, 8.0, 1.0)
    assert len(mem.bans) == 1 and len(mem.junctions) == 1
    p = tmp_path / "m.json"
    mem.save(p)
    back = MapMemory.load(p)
    assert back.summary() == mem.summary() and back.offsets == mem.offsets and back.roads == mem.roads
    f = back.offset_field()
    near, far = f(np.array([[11.0, 10.0], [500.0, 500.0]]))
    assert 1.5 < near[0] < 3.2 and np.hypot(*far) < 1e-6           # where measured / nothing far away


def test_a_drive_over_a_road_the_map_is_missing_puts_it_in(town):
    m = nav_map_of(town, "road", "drop=0.2", 0)
    on_map = {e.way for e in m.edges}
    dropped = [e for e in nav_map_of(town, "road").edges if e.way not in on_map]
    assert dropped
    mem = MapMemory("1018")
    for e in dropped:
        learn_drive(town, m, _route_over(town, e.way), mem)
    assert len(mem.roads) >= 1
    lm = LearnedNavMap(m, mem)
    assert isinstance(lm, RoadNavMap) and lm.roads_added >= 1
    pairs = {frozenset((e.a, e.b)) for e in dropped}
    added = [e for e in lm.edges if str(e.way).startswith("learned")]
    assert added and all(frozenset((e.a, e.b)) in pairs for e in added)     # between the dropped road's junctions
    centres = [Polyline(np.asarray(e.pts, float)) for e in nav_map_of(town, "road").edges]
    for rec in mem.roads:                                       # at the road's middle, not the lane driven (1.75 m off)
        p = np.asarray(rec["pts"])[len(rec["pts"]) // 2]
        assert min(abs(P.project(p)[1]) for P in centres) < 0.75
    # a drive on the map's own roads learns no road (nor on a map whose geometry is off)
    for err in (None, "shift=10"):
        mm = nav_map_of(town, "road", err, 0)
        clean = MapMemory("1018")
        rng = np.random.default_rng(5)
        for _ in range(3):
            learn_drive(town, mm, random_route(town, rng, 800.0), clean)
        assert not clean.roads and not clean.two_way and clean.offsets


def test_the_trips_on_the_learnt_map_are_shorter_and_told_right(town):
    m = nav_map_of(town, "road", "drop=0.2", 0)
    mem = MapMemory("1018")
    rng = np.random.default_rng(1)
    for _ in range(10):
        learn_drive(town, m, random_route(town, rng, 1000.0), mem)
    for ep in (9990, 9991):
        trip, nr, mt = trip_route(town, np.random.default_rng(ep), LEN, nav=m)
        a = walk(town, nr, mt, "fused")
        lm = LearnedNavMap(mt, mem)
        b = walk(town, lm.plan(trip_start(trip), trip.goal), lm, "fused", memory=mem)
        assert b["length"] < 0.8 * a["length"]                    # the roads it was missing, used
        assert b["cmd"].mean() < 0.2 * a["cmd"].mean()


def test_a_shifted_map_is_moved_back_where_cars_have_been(town):
    m = nav_map_of(town, "road", "shift=10", 0)
    mem = MapMemory("1018")
    rng = np.random.default_rng(1)
    for _ in range(6):
        learn_drive(town, m, random_route(town, rng, 1000.0), mem)
    lm = LearnedNavMap(m, mem)
    pts = np.array([np.asarray(p, float) for x, y, *_ in mem.offsets[::10] for p in [(x, y)]])
    assert np.hypot(*lm.shift(pts).T).mean() < 0.5 * np.hypot(*m.shift(pts).T).mean()
    trip, nr, mt = trip_route(town, np.random.default_rng(9990), LEN, nav=m)
    a = walk(town, nr, mt, "fused")
    lm = LearnedNavMap(mt, mem)
    b = walk(town, lm.plan(trip_start(trip), trip.goal), lm, "fused", memory=mem)
    assert b["tp"].mean() < 0.6 * a["tp"].mean()                   # far target points too


@pytest.fixture(scope="module")
def mini():
    return osm_town(BBOX, osm=mini_osm(), name="mini")


def test_a_turn_found_missing_is_planned_without_next_time(mini):
    w = nav_map_of(mini, "road")
    bad = RoadNavMap(mini, [replace(e, oneway=False) if e.oneway else e for e in w.edges], w.node_xy, w.signals,
                     w.node_r, w.turn_label, world=w.world)
    start = nav_map_of(mini, "town").snap((90.0, -40.0), heading=-math.pi / 2)[0][1]   # south on the east road
    goal = (45.0, -140.0)                                       # on the one-way link, driven west to east
    nr = bad.plan(start, goal)
    assert [e["kind"] for e in nr.events] == ["junction"]       # the link the wrong way: no lane (P1)
    assert not world_makes(bad, nr.events[0]["ban"])
    mem = MapMemory("mini")
    mem.absorb(bad, None, nr, nr.route.s_end)
    assert len(mem.bans) == 1
    again = LearnedNavMap(bad, mem).plan(start, goal)
    assert again is not None and not again.events and again.route.lanes == nr.route.lanes
    unreached = MapMemory("mini")
    unreached.absorb(bad, None, nr, nr.route.s_start)            # the car did not get there: nothing learnt
    assert not unreached.bans


def test_a_turn_the_world_makes_is_not_remembered_as_missing(town):
    # P1's Matcher follows from the lane the car is in: a mismatch there may be only that lane's (too late to change)
    m = nav_map_of(town, "road")
    trip, nr, mt = trip_route(town, np.random.default_rng(9990), LEN, nav=m)
    turns = [tuple(t[:3]) for t in nr.map_routes[0].turns if t[3] is not None]
    assert turns and all(world_makes(m, t) for t in turns)
    fake = {"kind": "junction", "pos": (0.0, 0.0), "map_s": 0.0, "ban": turns[0]}
    nr.events, nr.map_switch = [fake], [nr.route.s_start, nr.route.s_start]
    mem = MapMemory("1018")
    mem.absorb(m, None, nr, nr.route.s_end)
    assert not mem.bans


def test_env_map_memory(tmp_path, town):
    cfg = EnvConfig()
    cfg.town = town_config("twophase")
    cfg.render_rgb = cfg.render_seg = False
    cfg.traffic.max_vehicles = 0
    cfg.traffic.max_peds = 0
    env = KeiEnv(cfg)
    m = nav_map_of(town, "road", "drop=0.2", 0)
    mem = MapMemory("1018")
    rng = np.random.default_rng(1)
    for _ in range(10):
        learn_drive(town, m, random_route(town, rng, 1000.0), mem)
    mem.add_junction(1e4, 1e4, 8.0, 0.0)                         # (far away: on no route)
    kw = dict(town_seed=town, episode_seed=9991, route_length=LEN, render=False, via_nav=True, nav_map="road",
              map_error="drop=0.2")
    env.reset(**kw, guide="fused")
    plain = env.nav.length
    env.reset(**kw, guide="fused", map_memory=mem)
    assert isinstance(env._nav_map, LearnedNavMap) and env.nav.length < plain
    assert isinstance(env._guide, FusedGuidance) and any(k[0] == "memory" for k in env._guide.st.junctions)
    for _ in range(30):
        env.step(env.expert_action())
    n = len(mem.offsets)
    env._finish("success")                                      # what it found, remembered (here: offsets measured)
    assert len(mem.offsets) >= n
    p = tmp_path / "1018.json"
    mem.save(p)
    env.reset(**kw, guide="map", map_memory=str(tmp_path / "{town}.json"))
    assert isinstance(env._nav_map, LearnedNavMap) and env.nav.length < plain
    with pytest.raises(ValueError):
        env.reset(town_seed=town, episode_seed=1, render=False, map_memory=mem)     # no destination
