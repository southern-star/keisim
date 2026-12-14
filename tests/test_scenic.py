"""Standalone scenery is optional. Geometry, route and export work without Chrome or torch."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from keisim.config import EnvConfig, SEM
from keisim.env import KeiEnv
from keisim.scenic import DRIVES, scenic_route, scenic_town
from scripts.export_town import export_town


def empty_road(renderer=None):
    cfg = EnvConfig()
    cfg.traffic.max_vehicles = cfg.traffic.max_peds = 0
    cfg.render_seg = cfg.render_rgb = renderer is not None
    if renderer:
        cfg.renderer = renderer
    return KeiEnv(cfg)


@pytest.mark.parametrize("theme", DRIVES)
def test_scenic_export(theme):
    town = scenic_town(theme)
    data = export_town(town)
    assert data["format"] == "keisim-town" and data["version"] == 1
    assert not data["far_town"] and not data["parcels"]
    assert not town.buildings and not town.signal_heads
    line = np.array(data["roads"][0]["center"])
    assert np.all(np.diff(line[:, 1]) > 0)
    assert np.allclose(line, town.roads[0].center, atol=5.1e-5)
    assert len(data["lane_graph"]["lanes"]) == 2
    assert bool(data.get("guardrails")) == bool(DRIVES[theme].rail)
    assert all(b[0] > a[0] + 20 for a, b in zip(data["scenic"]["levels"], data["scenic"]["levels"][1:]))
    published = Path(__file__).parents[1] / "web" / "towns" / f"town_{town.name}.json"
    # Contours come from OpenCV and can vary in their start vertex between builds.
    reference = json.loads(published.read_text(encoding="utf-8"))
    for field in ("name", "scenic", "roads", "lane_graph", "guardrails", "cfg"):
        assert reference.get(field) == data.get(field)


@pytest.mark.parametrize("theme", DRIVES)
@pytest.mark.parametrize("reverse", [False, True])
def test_scenic_expert(theme, reverse):
    town = scenic_town(theme)
    env = empty_road()
    route = scenic_route(town, reverse=reverse)
    try:
        env.reset(town_seed=town, route=route, episode_seed=1)
        for _ in range(3000):
            _, _, done, info = env.step(env.expert_action())
            if done:
                break
        assert done and info["status"] == "success"
        assert not env.infractions
    finally:
        env.close()


@pytest.mark.skipif(not os.getenv("TEST_SCENIC_WEBGL"), reason="requires web/node_modules and local Chrome")
def test_scenic_keiview():
    env = empty_road("keiview")
    try:
        for theme, drive in DRIVES.items():
            town = scenic_town(theme)
            env.reset(town_seed=town, route=scenic_route(town), episode_seed=1)
            [(rgb, seg)], [depth] = env.render_cameras_depth()
            assert rgb.shape[:2] == seg.shape == depth.shape
            assert rgb.std() > 8
            assert depth.dtype == np.uint16
            assert (seg == SEM["road"]).sum() > 200
            assert (seg == SEM["terrain"]).any()
            if drive.center != "none":
                assert (seg == SEM["marking"]).any()
            if drive.rail:
                assert (seg == SEM["pole"]).any()
            assert np.median(depth[seg == SEM["road"]]) > 0
    finally:
        env.close()
