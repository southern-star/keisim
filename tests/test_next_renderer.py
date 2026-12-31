"""keisim/render/next.py: KeiSim Next as the simulator's camera, to collect teaching material in the training town."""
import math
import os
import re
import shutil
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from keisim.config import SEM, EnvConfig, set_camera_rig  # noqa: E402
from keisim.env import KeiEnv  # noqa: E402
from keisim.render.next import HOURS, MOODS, NextRenderer, house_boxes, keep_lamps, mood_name  # noqa: E402
from keisim.training_town import numbered_town, round_route  # noqa: E402

CHROME = next((p for p in (os.environ.get("CHROME", ""), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                           "/usr/bin/google-chrome", "/usr/bin/chromium") if p and os.path.exists(p)), None)


def test_a_lamp_of_one_pixel_is_still_there_at_half_size():
    for y, x in ((10, 20), (11, 21), (10, 21), (159, 319)):
        seg = np.full((160, 320), SEM["building"], np.uint8)
        seg[y, x] = SEM["tl_red"]
        half = keep_lamps(seg)[::2, ::2]
        assert (half == SEM["tl_red"]).sum() == 1 and half[y // 2, x // 2] == SEM["tl_red"]
        assert (seg != SEM["building"]).sum() == 4


def test_houses_become_the_boxes_that_hide_cars():
    c, s = math.cos(0.4), math.sin(0.4)
    corner = [(x * c - y * s + 5, x * s + y * c - 3) for x, y in ((-4, -2), (4, -2), (4, 2), (-4, 2))]
    box, = house_boxes([5, -3, *np.ravel(corner)])
    assert np.allclose([box["x"], box["y"], box["yaw"], box["l"], box["w"]], [5, -3, 0.4, 8, 4])


def test_the_moods_are_those_of_the_page():
    with open(os.path.join(ROOT, "web", "next", "src", "world", "training", "training.js")) as f:
        body = f.read().split("export function mood(")[1].split("\n}")[0]
    assert set(re.findall(r"\['(\w+)', '(\w+)'\]", body)) == set(MOODS)
    assert len({mood_name(k) for k in range(len(MOODS))}) == len(MOODS) and set(HOURS) == {sky for sky, _ in MOODS}


def test_the_builder_sends_all_that_the_page_waits_for():
    """(a comment in the middle of a line once kept the parked cars and the places of the poles from being sent)"""
    src = os.path.join(ROOT, "web", "next", "src", "world", "training")
    with open(os.path.join(src, "training.js")) as f:
        waits = set(re.findall(r"m\.type === '(\w+)'", f.read()))
    with open(os.path.join(src, "builder.js")) as f:
        sent = set(re.findall(r"type: '(\w+)'", re.sub(r"(?m)(^|\s)//.*$", "", f.read())))
    assert {"posts", "cars", "mesh"} <= waits <= sent


def test_only_the_cameras_of_keipilot_mc():
    with pytest.raises(ValueError):
        NextRenderer(EnvConfig().cameras)


@pytest.mark.skipif(not (CHROME and shutil.which("node") and os.path.isdir(os.path.join(ROOT, "web", "node_modules"))),
                    reason="needs Chrome, node and `npm install` in web/")
def test_a_moment_of_the_simulator_in_pictures():
    cfg = set_camera_rig(EnvConfig(), "wide_narrow")
    cfg.renderer, cfg.render_rgb, cfg.render_seg = "next", False, False
    town, rng = numbered_town(12), np.random.default_rng(1)
    cfg.town = town.cfg
    env = KeiEnv(cfg)
    try:
        env.reset(town_seed=town, episode_seed=5, render=False, route=round_route(town, rng, 300.0))
        assert len(town.buildings) > 500 and env.weather.name in {mood_name(k) for k in range(len(MOODS))}
        for offset in (None, (0.5, 0.1, 0.01)):
            views = env.render_cameras(offset=offset)
            assert [v[0].shape for v in views] == [(160, 320, 3)] * 2 and [v[1].shape for v in views] == [(160, 320)] * 2
            for bgr, seg in views:
                assert 40 < bgr.mean() < 200 and bgr.std() > 15 and seg.max() < len(SEM)
                assert np.isin(seg[-20:, 120:200], (SEM["road"], SEM["marking"], SEM["vehicle"])).mean() > 0.6
        for _ in range(20):
            env.step(env.expert_action())
        env.render_cameras()            # (raises when the lights of the page are not the simulator's)
    finally:
        env.close()
