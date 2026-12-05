"""The ground the car sees, built from the rig's cameras (keisim/localmap.py CameraLocalMap, navigation P4c,
docs/learned_map.md 12). Run: python -m pytest tests/test_camera_map.py -q"""
import math
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keisim.config import CAMERA_RIGS, SEM, EnvConfig, set_camera_rig, town_config  # noqa: E402
from keisim.env import KeiEnv  # noqa: E402
from keisim.fusion import FusedGuidance  # noqa: E402
from keisim.localmap import (OTHER, ROAD, SOLID, UNSEEN, WALK, CameraLocalMap, OracleLocalMap, View,  # noqa: E402
                             cut_far, empty_scene, ground_raster, sim_views)
from keisim.navigation import nav_map_of, trip_route  # noqa: E402
from keisim.render import rays as RY  # noqa: E402
from keisim.render.camera import StaticScene, make_weather  # noqa: E402
from keisim.render.maptex import MapTexture  # noqa: E402
from keisim.render.rig import make_renderer  # noqa: E402
from keisim.roadnet import Town  # noqa: E402

LEN = 1200.0


@pytest.fixture(scope="module")
def town():
    return Town(1010, town_config("twophase"))


@pytest.fixture(scope="module")
def views(town):
    tex, static = MapTexture(town), StaticScene(town)
    return sim_views([make_renderer(town, tex, static, c) for c in CAMERA_RIGS["wide_narrow"]], empty_scene(town))


@pytest.fixture(scope="module")
def route(town):
    m = nav_map_of(town, "road", None, 0)
    return trip_route(town, np.random.default_rng(9990), LEN, nav=m)[1].route


def _pose(r, s):
    xy = r.poly.interp(s)
    return float(xy[0]), float(xy[1]), float(r.poly.heading(s))


def test_the_cameras_see_the_ground_as_it_is(town, views, route):
    R, truth = ground_raster(town)
    cam, orc = CameraLocalMap(town, views), OracleLocalMap(town)
    s = route.s_start + 50.0
    pose = _pose(route, s)
    assert cam.observe(pose) and not cam.observe(pose)              # a keyframe, then not again
    orc.observe(pose)
    g, go = cam.grid(pose), orc.grid(pose)
    xy, yaw = np.array(pose[:2]), pose[2]
    assert g.at(route.poly.interp(s + 20.0)) == ROAD                # the road ahead
    assert g.at(route.poly.interp(s - 20.0)) == UNSEEN              # nothing behind yet
    assert g.at(xy + 45.0 * np.array([math.cos(yaw), math.sin(yaw)])) == UNSEEN      # nor beyond its range
    seen = g.cls != UNSEEN
    assert 0.4 < seen.sum() / (go.cls != UNSEEN).sum() < 1.1        # less than the oracle: not where pixels disagree
    tr = truth[g.r0:g.r0 + g.cls.shape[0], g.c0:g.c0 + g.cls.shape[1]]
    assert ((g.cls[seen] == ROAD) == (tr[seen] == ROAD)).mean() > 0.9         # road where the town has it
    # driven on: the cells kept are the last keyframes'; a cell keeps what its finest view saw. (ground_raster's road
    # is up to a quarter of a cell wider each side than the town's, Raster.fill: the camera's road is a little less.)
    for s2 in np.arange(s, s + 60.0, 1.0):
        cam.observe(_pose(route, s2))
        orc.observe(_pose(route, s2))
    g, go = cam.grid(_pose(route, s + 59.0)), orc.grid(_pose(route, s + 59.0))
    seen = g.cls != UNSEEN
    assert 0.8 < seen.sum() / (go.cls != UNSEEN).sum() < 1.1        # ... filled in from nearer keyframes
    tr = truth[g.r0:g.r0 + g.cls.shape[0], g.c0:g.c0 + g.cls.shape[1]]
    cr, tr = g.cls[seen] == ROAD, tr[seen] == ROAD
    assert (cr == tr).mean() > 0.97 and (cr & tr).sum() > 0.98 * cr.sum() and (cr & tr).sum() > 0.92 * tr.sum()
    assert g.at(route.poly.interp(s + 30.0)) == ROAD                # behind the car now, seen before


def test_a_depth_off_the_ground_is_not_ground(town, views, route):
    pose = _pose(route, route.s_start + 50.0)
    vs = views(pose)

    def flat(v, scale=1.0):
        """v with the depth of KeiSim's flat ground (times scale) for every pixel that looks down."""
        C, _ = RY.level_frame(v.cfg, *pose)
        d = RY.camera_rays(v.cfg, 2)
        r = np.where(d[..., 1] > 1e-6, C[2] / np.maximum(d[..., 1], 1e-9), 0.0)
        return replace(v, depth=r * scale)

    a = CameraLocalMap(town, lambda p: vs)
    b = CameraLocalMap(town, lambda p: [flat(v) for v in vs])
    c = CameraLocalMap(town, lambda p: [flat(v, 0.5) for v in vs])      # every point half way: in the air
    for lm in (a, b, c):
        lm.observe(pose)
    ga, gb, gc = a.grid(pose), b.grid(pose), c.grid(pose)
    road = ga.cls == ROAD
    assert ((gb.cls == ROAD) & road).sum() > 0.97 * road.sum()       # the ground's own depth: the same ground
    assert not np.isin(gc.cls, [ROAD, WALK, OTHER]).any()            # off the ground: none of it (buildings only)
    # a building's pixel is put in where its depth puts it
    v = vs[0]
    C, Rm = RY.level_frame(v.cfg, *pose)
    seg = np.full_like(v.seg, SEM["sky"])
    i, j = v.seg.shape[0] // 2, v.seg.shape[1] // 2                 # straight ahead, at the horizon
    seg[i, j] = SEM["building"]
    dep = np.zeros(v.seg.shape)
    dep[i, j] = 25.0
    d = CameraLocalMap(town, lambda p: [replace(v, seg=seg, depth=dep)])
    d.observe(pose)
    P = RY.unproject(25.0, RY.camera_rays(v.cfg, 2)[i, j], C, Rm)
    gd = d.grid(pose)
    R = d.R
    px = np.rint(R.to_px(P[:2])).astype(int)
    assert gd.cls[px[1] - gd.r0, px[0] - gd.c0] == SOLID and (gd.cls == SOLID).sum() == 1


def _env():
    cfg = set_camera_rig(EnvConfig(), "wide_narrow")
    cfg.town = town_config("twophase")
    cfg.render_rgb = cfg.render_seg = False
    cfg.traffic.max_vehicles = 0
    cfg.traffic.max_peds = 0
    return KeiEnv(cfg)


def test_env_guide_fused_with_the_cameras(town):
    env = _env()
    kw = dict(town_seed=town, episode_seed=9990, route_length=LEN, render=False, via_nav=True, nav_map="road",
              guide="fused")
    env.reset(**kw)
    for _ in range(60):
        env.step(env.expert_action())
    log_oracle = list(env.guide_log)
    env.reset(**kw, local_map="truth")
    assert isinstance(env._guide, FusedGuidance) and isinstance(env._guide.lm, CameraLocalMap)
    for _ in range(60):
        env.step(env.expert_action())
    assert env._guide.lm.k > 5                                       # keyframes taken from the cameras
    assert len(env.guide_log) == len(log_oracle)
    assert max(abs(a[0] - b[0]) for a, b in zip(log_oracle, env.guide_log)) < 0.5      # a clean map: the same
    asked = []

    def ground(imgs):                    # a stand-in for a model: the images it is given, the road everywhere
        asked.append(len(imgs))
        return [(np.full((80, 160), SEM["road"], np.uint8), np.zeros((80, 160))) for _ in imgs]
    env.reset(**kw, local_map="model", local_ground=ground)
    for _ in range(30):
        env.step(env.expert_action())
    assert asked and set(asked) == {2}                               # both cameras' images, at the keyframes
    with pytest.raises(ValueError):
        env.reset(**kw, local_map="model")                          # no model given
    with pytest.raises(ValueError):
        env.reset(**kw, local_map="lidar")
    env.reset(**kw, local_map="model", local_ground=ground, local_see={"wide": 20.0})
    assert isinstance(env._guide.lm, CameraLocalMap)
    for see in ({"side": 20.0}, None):                                # a camera the rig does not have; the oracle
        with pytest.raises(ValueError):
            env.reset(**kw, local_map="model" if see else "oracle", local_ground=ground,
                      local_see=see or {"wide": 20.0})


def test_cut_far_takes_a_cameras_far_labels_as_sky():
    wide, narrow = CAMERA_RIGS["wide_narrow"]
    seg = np.full((4, 5), SEM["road"], np.uint8)
    seg[0] = SEM["building"]
    depth = np.tile(np.array([0.0, 10.0, 19.9, 20.1, 35.0]), (4, 1))
    given = [View(wide, seg, depth), View(narrow, seg, depth), View(wide, seg, None)]
    got = cut_far(lambda pose: given, {"wide": 20.0})((0.0, 0.0, 0.0))
    far = depth > 20.0
    assert (got[0].seg[far] == SEM["sky"]).all() and (got[0].seg[~far] == seg[~far]).all()    # buildings too
    assert got[0].depth is depth and got[0].cfg is wide
    assert got[1] is given[1] and got[2] is given[2]               # another camera; no depth to cut by
    assert (seg[far] != SEM["sky"]).all()                          # (the views given are left as they were)


def test_keiview_views(town, route):
    """keiview_views on a stand-in for KeiView (render_rig_depth: full-resolution labels and depth codes; here KeiSim's
    labels and the flat ground's depth): the same ground as KeiSim's views without depth."""
    from keisim.localmap import keiview_views
    cams = CAMERA_RIGS["wide_narrow"]
    tex, static = MapTexture(town), StaticScene(town)
    rend = [make_renderer(town, tex, static, c) for c in cams]
    scene = empty_scene(town)
    weather = make_weather("noon", np.random.default_rng(0))
    calls = []

    class FakeKV:
        def render_rig_depth(self, pose, sc, t, want_rgb=True, want_seg=True):
            calls.append((sc is scene, t, want_rgb, want_seg))
            imgs, deps = [], []
            for c, r in zip(cams, rend):
                seg = r.render(pose, sc, weather, want_rgb=False, want_seg=True)[1]
                C, _ = RY.level_frame(c, *pose)
                d = RY.camera_rays(c)
                deps.append(RY.encode_depth(np.where(d[..., 1] > 1e-6, C[2] / np.maximum(d[..., 1], 1e-9), 0.0)))
                imgs.append((None, seg))
            return imgs, deps

    pose = _pose(route, route.s_start + 50.0)
    kv = CameraLocalMap(town, keiview_views(FakeKV(), cams, scene, 3.0))
    sim = CameraLocalMap(town, sim_views(rend, scene))
    kv.observe(pose)
    sim.observe(pose)
    assert calls == [(True, 3.0, False, True)]
    a, b = kv.grid(pose).cls == ROAD, sim.grid(pose).cls == ROAD
    assert (a & b).sum() > 0.97 * b.sum() and (a & b).sum() > 0.97 * a.sum()


def test_env_keiview_has_the_town_before_the_first_keyframe(town):
    """KeiEnv with KeiView and a camera map (local_map truth): reset loads the town into KeiView before the fused
    guidance's first keyframe draws (KeiView raised 'no town loaded' when reset loaded it last)."""
    cams = CAMERA_RIGS["wide_narrow"]
    tex, static = MapTexture(town), StaticScene(town)
    rend = [make_renderer(town, tex, static, c) for c in cams]
    weather = make_weather("noon", np.random.default_rng(0))
    calls = []

    class FakeKV:                            # KeiView's calls, drawn by KeiSim (labels and the flat ground's depth)
        loaded = False

        def load_town(self, seed, cfg=None):
            calls.append("load")
            self.loaded = True

        def new_episode(self, rng=None):
            calls.append("episode")

        def render_rig_depth(self, pose, sc, t, want_rgb=True, want_seg=True):
            if not self.loaded:
                raise RuntimeError("KeiView render: no town loaded")
            calls.append("draw")
            imgs, deps = [], []
            for c, r in zip(cams, rend):
                seg = r.render(pose, sc, weather, want_rgb=False, want_seg=True)[1]
                C, _ = RY.level_frame(c, *pose)
                d = RY.camera_rays(c)
                deps.append(RY.encode_depth(np.where(d[..., 1] > 1e-6, C[2] / np.maximum(d[..., 1], 1e-9), 0.0)))
                imgs.append((None, seg))
            return imgs, deps

        def close(self):
            pass

    env = _env()
    env.cfg.renderer = "keiview"
    env._keiview = FakeKV()
    env.reset(town_seed=town, episode_seed=9990, route_length=LEN, render=False, via_nav=True, nav_map="road",
              guide="fused", local_map="truth")
    assert calls[:3] == ["load", "episode", "draw"]           # the first keyframe, drawn in reset
    assert env._guide.lm.k == 1
