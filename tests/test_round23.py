"""Round 23 (docs/roadmap.md 2q): out of a 止まれ road, a left turn waits at its entry for the right turn off the
priority road round the same corner (TownConfig.side_left_waits, label version 9)."""
import math
import os

import numpy as np
import pytest

from keisim.config import EnvConfig
from keisim.config import town_config as style_config
from keisim.env import KeiEnv
from keisim.realworld import OSM_BOXES, osm_town, town_config
from keisim.roadnet import Town
from keisim.route import LEFT_AHEAD, give_way_left_route
from keisim.traffic import ENTRY_PAST, YIELD_GAP
from test_realworld import BBOX, mini_osm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mini(side_left_waits=True):
    cfg = town_config()
    cfg.side_left_waits = side_left_waits
    return osm_town(BBOX, osm=mini_osm(), cfg=cfg, name="mini")


@pytest.fixture(scope="module")
def sapporo():
    n = "osm_sapporo_n"
    return osm_town(OSM_BOXES[n], cache=os.path.join(ROOT, "data", "osm", n + ".json"), name=n)


def corners(town):
    """(right turn, left turn) connectors round the same corner at the priority crossings, by who leaves the 止まれ road."""
    L, out = town.lanes, {"left from the minor road": [], "right from the minor road": []}
    for J in town.junctions:
        if J.signalized or len(J.arms) < 3:
            continue
        group = town._priority_groups(J)
        for c in J.connectors:
            for b in L[c].mirrored:
                who = group[L[c].pred[0]], group[L[b].pred[0]]
                if who == (0, 1):
                    out["left from the minor road"].append((L[c], L[b]))
                elif who == (1, 0):
                    out["right from the minor road"].append((L[c], L[b]))
    return out


def env_in(town):
    cfg = EnvConfig(town=town.cfg, render_rgb=False, render_seg=False)
    cfg.traffic.max_vehicles = cfg.traffic.max_peds = 0
    env = KeiEnv(cfg)
    env.reset(town, episode_seed=6, route_length=300, render=False)
    return env


def car(lane, front, nxt, v, length=4.4, waits=False):
    """A row of Traffic.yield_tables: a car whose front bumper is `front` m along the lane."""
    return {lane.id: [(front - length / 2, v, length, False, nxt, None, waits)]}


def test_who_waits_at_the_corner():
    town = mini()
    got = corners(town)
    assert got["left from the minor road"] and got["right from the minor road"]
    for a, b in got["left from the minor road"]:
        assert b.id in a.only_inside and [y[0] for y in b.entry_yields].count(a.id) == 1
        assert a.id not in {y[0] for y in b.yields}
        assert town.lanes[b.pred[0]].stop_sign_s is not None
    for a, b in got["right from the minor road"]:           # that one waits as before
        assert b.id not in a.only_inside and a.id not in {y[0] for y in b.entry_yields}


def test_off_is_the_old_rule_and_wait_points_stay():
    new, old = mini(), mini(False)
    assert not any(c.only_inside or c.entry_yields for c in old.lanes)
    for p, q in zip(new.lanes, old.lanes):
        assert p.yields == q.yields and p.wait_s == q.wait_s and p.mirrored == q.mirrored


def test_right_turn_waits_only_for_a_car_already_in():
    for flag in (True, False):
        town = mini(flag)
        tr = env_in(town).world.traffic
        a, b = corners(town)["left from the minor road"][0]
        lane, y = town.lanes[b.pred[0]], [q for q in a.yields if q[0] == b.id]

        def tta(on):
            return tr.min_arrival(a, 0.0, on, yields=y)
        at_line = tta(car(lane, lane.stop_sign_s - 0.3, b.id, 0.0))
        creeping = tta(car(lane, lane.length - 0.2, b.id, 1.5))
        assert (at_line == creeping == math.inf) if flag else (at_line < YIELD_GAP and creeping < YIELD_GAP)
        assert tta(car(lane, lane.length + ENTRY_PAST + 0.3, b.id, 1.5)) < YIELD_GAP       # its centre still on the approach
        assert tta(car(lane, lane.length + ENTRY_PAST + 0.3, -1, 1.5)) == math.inf         # going another way
        assert tta(car(b, b.length / 2, None, 0.0)) < YIELD_GAP                            # standing in the junction


def test_left_turn_waits_for_the_right_turn_at_its_entry():
    town = mini()
    tr = env_in(town).world.traffic
    a, b = corners(town)["left from the minor road"][0]
    main = town.lanes[a.pred[0]]
    come = tr.min_arrival(b, 0.0, car(main, main.length - 3.0, a.id, 5.0), yields=b.entry_yields)
    assert come < YIELD_GAP
    assert tr.min_arrival(b, 0.0, car(main, main.length - 3.0, -1, 5.0), yields=b.entry_yields) == math.inf
    # the expert counts it only once it is in the junction (inside)
    assert tr.min_arrival(b, 0.0, car(main, main.length - 3.0, a.id, 5.0), yields=b.entry_yields, inside=True) == math.inf
    assert tr.min_arrival(b, 0.0, car(a, 2.0, None, 3.0), yields=b.entry_yields, inside=True) < YIELD_GAP
    # never both: a car at the 止まれ line does not hold the right turn that holds it
    assert tr.min_arrival(a, 0.0, car(town.lanes[b.pred[0]], town.lanes[b.pred[0]].stop_sign_s - 0.3, b.id, 0.0),
                          yields=[q for q in a.yields if q[0] == b.id]) == math.inf


@pytest.mark.parametrize("x,binds", [(-3.0, True), (-0.2, True), (ENTRY_PAST + 0.3, False)])
def test_expert_waits_at_the_entry(x, binds):
    """x: the ego's front bumper from the connector's start. Past the entry the right turn waits for the ego."""
    from keisim.config import EnvConfig
    from keisim.env import KeiEnv
    town = mini()
    cfg = EnvConfig(town=town.cfg, render_rgb=False, render_seg=False)
    cfg.traffic.max_vehicles = cfg.traffic.max_peds = 0
    env = KeiEnv(cfg)
    for ep in range(40):
        env.reset(town, episode_seed=ep, route_length=300, render=False)
        jn = next((j for j in env.route.junctions if town.lanes[j["lane"]].entry_yields), None)
        if jn is not None:
            break
    assert jn is not None
    conn, tr, ego = town.lanes[jn["lane"]], env.world.traffic, env.world.ego

    def plan(entry):
        tr.min_arrival = lambda c, t, on, moving_only=False, yields=None, inside=False: entry if yields is conn.entry_yields and inside else math.inf
        s = jn["s_in"] + x - ego.LENGTH / 2
        p0, p1 = env.route.poly.interp(np.array([s, s + 0.5]))
        ego.v, ego.x, ego.y = 1.0, float(p0[0]), float(p0[1])
        ego.yaw = float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        return env.expert.plan(pose=(ego.x, ego.y, ego.yaw), s=s)
    busy, clear = plan(3.0), plan(math.inf)
    assert clear["yield_tta"] == 8.0
    assert busy["yield_tta"] == (3.0 if binds else 8.0)
    assert busy["target_speed"] <= clear["target_speed"]
    if x == -0.2:
        assert busy["target_speed"] < 1.2 < clear["target_speed"]


def test_lane_graph_carries_the_rule():
    """Towns the browser gets with KeiSim's own lanes (scripts/export_town.py lane_graph): both tables come along."""
    from keisim.bypass import bypass_town
    from scripts.export_town import lane_graph
    town = bypass_town()
    conns = [l for l in town.lanes if l.kind == "conn"]
    out = lane_graph(town)["conns"]
    assert any("entry" in d for d in out)
    for c, d in zip(conns, out):
        assert [conns[y[0]].id for y in d.get("entry", [])] == [y[0] for y in c.entry_yields]
        assert {conns[y[0]].id for y in d.get("yields", []) if len(y) == 4} == set(c.only_inside)


def test_near_route_puts_the_cars_by_the_route(sapporo):
    """TrafficConfig.near_route: the cars start on lanes near the ego's route, so max_vehicles is a real density there."""
    cfg = EnvConfig()
    cfg.town, cfg.render_rgb, cfg.render_seg = sapporo.cfg, False, False
    share = []
    for near in (0.0, 150.0):
        cfg.traffic.near_route, cfg.traffic.vehicle_spacing = near, (60.0, 60.0)
        env = KeiEnv(cfg)
        env.reset(town_seed=sapporo, episode_seed=5, route_length=300.0, render=False)
        pts, tr = env.route.poly.pts, env.world.traffic
        near_lanes = [np.min(np.hypot(*(sapporo.lanes[r[k]].pts[:, None] - pts[None]).transpose(2, 0, 1))) < 160.0
                      for r, k in zip(tr.route, tr.ri)]
        share.append(np.mean(near_lanes))
    assert share[0] < 0.5 and share[1] == 1.0


def test_via_left_route(sapporo):
    """route.give_way_left_route: the first junction is a left turn out of the minor road, close to the start."""
    for seed in range(5):
        r = give_way_left_route(sapporo, np.random.default_rng(seed), 300.0)
        jn = next(j for j in r.junctions if j["s_in"] > r.s_start)
        assert jn["turn"] == "left" and not jn["signalized"] and sapporo.lanes[jn["lane"]].yields
        assert jn["s_in"] - r.s_start <= LEFT_AHEAD
    assert give_way_left_route(Town(1, style_config("classic")), np.random.default_rng(0), 300.0) is None


def test_give_stops_counts_the_long_holds_apart():
    """tools/hold_delay_report.py: a give-way stop is made when the car stands within 3 s; the expert's hold is timed."""
    from tools.hold_delay_report import give_stops
    idx = (0, 1, 2, 3, 4)                   # t, v, reason, target_model, target_expert
    def route(v_after, held_steps):         # 10 Hz, the expert holds from t = 1 s for held_steps steps
        return [(k / 10, 3.0 if k < 15 else v_after, "yield", 3.0, 0.0 if 10 <= k < 10 + held_steps else 3.0)
                for k in range(60)]
    (held, made), = give_stops(route(0.0, 20), idx)
    assert made and abs(held - 2.0) < 1e-6
    (held, made), = give_stops(route(2.0, 5), idx)
    assert not made and abs(held - 0.5) < 1e-6
    assert give_stops(route(0.0, 0), idx) == []
