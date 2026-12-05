"""The map fitted onto what the car sees (keisim/localmap.py, keisim/fusion.py, navigation P4a, docs/learned_map.md).
Run: python -m pytest tests/test_fusion.py -q"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keisim.config import EnvConfig, town_config  # noqa: E402
from keisim.env import KeiEnv  # noqa: E402
from keisim.fusion import SIGMA_MAX, FusedGuidance, FusionState, map_raster, measure_offset, walk  # noqa: E402
from keisim.localmap import ROAD, SOLID, UNSEEN, OracleLocalMap, ground_raster  # noqa: E402
from keisim.navigation import nav_map_of, trip_route  # noqa: E402
from keisim.navmap import perturbed  # noqa: E402
from keisim.realworld import OSM_BOXES, osm_town  # noqa: E402
from keisim.roadnet import Town  # noqa: E402

LEN = 1200.0
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "osm")


@pytest.fixture(scope="module")
def towns():
    return {s: Town(s, town_config("twophase")) for s in (1010, 1018, 1019)}


def _trip(town, kind="road", err=None, ep=9990, length=LEN):
    m = nav_map_of(town, kind, err, 0)
    return trip_route(town, np.random.default_rng(ep), length, nav=m)


def _along(r, s0, s1, step=1.0):
    for s in np.arange(s0, s1, step):
        xy = r.poly.interp(s)
        yield s, xy, float(r.poly.heading(s))


def test_the_oracle_sees_the_ground_ahead_not_behind_buildings(towns):
    town = towns[1010]
    R, truth = ground_raster(town)
    assert (truth == ROAD).sum() > 0 and (truth == SOLID).sum() > 0
    _, nr, _ = _trip(town)
    r = nr.route
    lm = OracleLocalMap(town)
    s = r.s_start + 50.0
    xy, yaw = r.poly.interp(s), float(r.poly.heading(s))
    assert lm.observe((xy[0], xy[1], yaw)) and not lm.observe((xy[0], xy[1], yaw))     # a keyframe, then not again
    g = lm.grid((xy[0], xy[1], yaw))
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    assert g.at(r.poly.interp(s + 20.0)) == ROAD                 # the road ahead
    assert g.at(r.poly.interp(s - 20.0)) == UNSEEN               # nothing behind yet (a first keyframe)
    assert g.at(xy + 1.0 * fwd) == UNSEEN                        # nor below the cameras
    assert g.at(xy + 45.0 * fwd) == UNSEEN                       # nor beyond its range
    seen = g.cls != UNSEEN
    assert (g.cls[seen] == truth[g.r0:g.r0 + g.cls.shape[0], g.c0:g.c0 + g.cls.shape[1]][seen]).all()
    # behind a building: some cells within range are not seen
    rr, cc = np.nonzero(g.cls == SOLID)
    assert len(rr) and ((truth[g.r0:g.r0 + 200, g.c0:g.c0 + 200] == SOLID) & ~seen).sum() > len(rr)
    for s2, p, h in _along(r, s, s + 30.0):                     # driven on, what was ahead is behind and remembered
        lm.observe((p[0], p[1], h))
    assert lm.grid((p[0], p[1], h)).at(r.poly.interp(s + 5.0)) == ROAD


def test_the_offset_of_a_map_moved_bodily_is_measured(towns):
    town = towns[1010]
    m = nav_map_of(town, "road")
    _, nr, _ = _trip(town)
    r = nr.route
    lm = OracleLocalMap(town)
    for s, xy, yaw in _along(r, r.s_start, r.s_start + 120.0):
        lm.observe((xy[0], xy[1], yaw))
    for const in ((3.0, -2.0), (-6.0, 4.5)):
        p = perturbed(m, "shift=5", 0)
        p.shift = (lambda q, c=np.array(const): np.zeros_like(np.asarray(q, float)) + c)
        got = measure_offset(lm.grid((xy[0], xy[1], yaw)), map_raster(p), np.zeros(2), np.eye(2) * 12.0 ** 2)
        assert got is not None and got[0] is not None
        z, cov, _ = got
        sd = np.sqrt(np.linalg.eigvalsh(cov))
        good = sd < 2.0
        assert good.any()                                        # across the road at least
        lam, V = np.linalg.eigh(cov)
        for k in range(2):                                       # where it says something, it is right
            if good[k]:
                assert abs(float(V[:, k] @ (z - np.array(const)))) < 0.6
            else:
                assert sd[k] == pytest.approx(SIGMA_MAX) and abs(float(V[:, k] @ z)) < 1e-6   # else: nothing


def test_on_a_clean_map_the_fused_guidance_is_the_maps(towns):
    for tn, ep in ((1010, 9990), (1018, 9991)):
        town = towns[tn]
        _, nr, mt = _trip(town, ep=ep)
        a, b = walk(town, nr, mt, "map"), walk(town, nr, mt, "fused")
        assert not b["found"] and not b["replans"]
        assert b["offset"].mean() < 0.5
        assert abs(b["tp"].mean() - a["tp"].mean()) < 0.2 and (b["cmd"] == a["cmd"]).all()


def test_a_shifted_map_is_moved_back(towns):
    pts_map = pts_fused = ang_map = ang_fused = 0.0
    for tn, ep in ((1010, 9990), (1018, 9990), (1019, 9991)):
        town = towns[tn]
        _, nr, mt = _trip(town, err="shift=10", ep=ep)
        a, b = walk(town, nr, mt, "map"), walk(town, nr, mt, "fused")
        pts_map, pts_fused = pts_map + a["pts"].mean(), pts_fused + b["pts"].mean()
        ang_map += np.percentile(a["angle"], 95)
        ang_fused += np.percentile(b["angle"], 95)
    assert pts_fused < 0.7 * pts_map and ang_fused < 0.7 * ang_map


def test_a_junction_the_map_is_missing_is_found_and_announced(towns):
    town = towns[1018]
    _, nr, mt = _trip(town, err="drop=0.2", ep=9990)
    a, b = walk(town, nr, mt, "map"), walk(town, nr, mt, "fused")
    assert any(f["kind"] == "junction" for f in b["found"])
    near_a, near_b = a["cmd"][a["near"]].mean(), b["cmd"][b["near"]].mean()
    assert near_a > 0.1 and near_b < 0.6 * near_a              # the turn there is told before the car gets there
    g = FusedGuidance(nr, mt, OracleLocalMap(town), None)
    for s, xy, yaw in _along(nr.route, nr.route.s_start, nr.route.s_end):
        g.update(xy, s, yaw)
    assert g.st.junctions and all(len(v) == 5 for v in g.st.junctions.values())


@pytest.fixture(scope="module")
def nishioi():
    return osm_town(OSM_BOXES["osm_nishioi"], cache=os.path.join(DATA, "osm_nishioi.json"), name="osm_nishioi")


def test_an_exit_the_world_does_not_have_is_seen_before_the_car_gets_there(nishioi):
    town = nishioi
    found = 0
    for ep in range(100, 120):                                   # (Nishioi's OSM map: 11 of these 20 trips meet a road
        #                                                          the town does not have; most are behind corner buildings)
        _, nr, mt = _trip(town, kind="osm", ep=ep, length=800.0)
        if nr is None or not nr.events:
            continue
        b = walk(town, nr, mt, "fused")
        for f in b["found"]:
            if f["kind"] == "no_exit":
                found += 1
                assert f["ahead"] >= 8.0
        assert all(x["ok"] for x in b["replans"])
    assert found > 0


def test_the_car_is_found_again_on_the_map_after_a_wrong_offset_at_a_bend_back(nishioi, monkeypatch):
    """Nishioi episode 100 starts up a road and turns sharply back onto another, close to it. An offset 14 m wrong back
    along the first road for the first 100 m (as mc14d's ground gave on the GPU PC, docs/learned_map/gpu_runs.md) draws
    the car's place on the map's line back onto the first road; once the offset is right again the place has to come
    back (it stayed at the route's start: the route ahead and the distance to go off by all the car drove)."""
    import keisim.fusion as F
    _, nr, mt = _trip(nishioi, ep=100, length=800.0)
    at = {}
    update, fuse = F.FusedGuidance.update, F.FusedGuidance._fuse

    def update_(self, xy, s, yaw=None):
        at["m"] = s - nr.route.s_start
        update(self, xy, s, yaw)

    def fuse_(self, pose):
        fuse(self, pose)
        if at["m"] < 100.0:
            self.st.offset.x = 14.0 * np.array([math.cos(math.radians(240)), math.sin(math.radians(240))])
    monkeypatch.setattr(F.FusedGuidance, "update", update_)
    monkeypatch.setattr(F.FusedGuidance, "_fuse", fuse_)
    w = walk(nishioi, nr, mt, "fused")
    assert w["offset"][:90].mean() > 13.0                     # (the offset was wrong)
    assert w["pts"][150:].mean() < 5.0 and w["goal"][150:].mean() < 15.0


def test_a_wrong_offset_held_too_surely_is_forgotten_and_found_again(towns, monkeypatch):
    """An offset 17 m and 20 m wrong, held to 0.5 m (as mc14d's far ground left it on Nishioi route 100, docs/
    learned_map.md 4.1): its window (3 sigma) cannot reach the right one, and nothing in it fits (the best scores below
    LOST_SCORE). It is forgotten and found again at the first keyframe; without that, it stays wrong. The fleet's
    drives never forget (refit=False)."""
    import keisim.fusion as F
    town = towns[1010]
    _, nr, mt = _trip(town)
    r = nr.route

    def drive(wrong):
        st = FusionState()
        st.offset.x, st.offset.P = np.array(wrong), np.eye(2) * 0.5 ** 2
        g = FusedGuidance(nr, mt, OracleLocalMap(town), mt.shift, st)
        for s, xy, yaw in _along(r, r.s_start, r.s_start + 50.0):
            g.update(xy, s, yaw)
        return st
    for wrong in ((12.0, -12.0), (20.0, 0.0)):
        st = drive(wrong)
        assert len(st.forgot) == 1 and np.hypot(*st.offset.x) < 1.0       # (a clean map: no offset)
        with monkeypatch.context() as mp:
            mp.setattr(F, "LOST_SCORE", -np.inf)
            assert np.hypot(*drive(wrong).offset.x) > 10.0
    # the fleet's drives (memory.learn_drive) never forget: refit=False
    lm, mask = OracleLocalMap(town), F.map_raster(mt)
    lm.reset()
    xy, yaw = r.poly.interp(r.s_start), float(r.poly.heading(r.s_start))
    assert lm.observe((xy[0], xy[1], yaw))
    grid = lm.grid((xy[0], xy[1], yaw))
    for refit, forgot in ((True, True), (False, False)):
        f = F.OffsetFilter()
        f.x, f.P = np.array((20.0, 0.0)), np.eye(2) * 0.5 ** 2
        assert F.fuse_offset(f, grid, mask, refit=refit)[1] is forgot
        assert bool(np.hypot(*f.x) < 1.0) == forgot


def test_env_guide_fused(towns):
    cfg = EnvConfig()
    cfg.town = town_config("twophase")
    cfg.render_rgb = cfg.render_seg = False
    cfg.traffic.max_vehicles = 0
    cfg.traffic.max_peds = 0
    env = KeiEnv(cfg)
    kw = dict(town_seed=towns[1010], episode_seed=9990, route_length=LEN, render=False, via_nav=True, nav_map="road")
    env.reset(**kw, guide="map")
    log_map = []
    for _ in range(60):
        env.step(env.expert_action())
    log_map = list(env.guide_log)
    obs = env.reset(**kw, guide="fused")
    assert isinstance(env._guide, FusedGuidance) and env.fused_replans == []
    assert obs["route_pts"].shape == (10, 2)
    for _ in range(60):
        env.step(env.expert_action())
    assert len(env.guide_log) == len(log_map)
    assert max(abs(a[0] - b[0]) for a, b in zip(log_map, env.guide_log)) < 0.5     # a clean map: about the same
    with pytest.raises(ValueError):
        env.reset(**kw, guide="fused", local_map="model")
    with pytest.raises(ValueError):
        env.reset(town_seed=towns[1010], episode_seed=1, render=False, guide="fused")   # no destination
