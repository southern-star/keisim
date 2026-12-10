"""scripts/hailo_calib.py (docs/raspi.md "Hailo-8L", H2): the images it keeps are the rig's camera images as the
environment draws them, in RGB, with the inputs OnnxAgent would get on that step; test-suite routes are refused.
keipilot/hailo_agent.py's normalize is the graph's own preprocessing. KeiSim's renderer only, a few seconds:
  uv run pytest tests/test_hailo_calib.py"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _calib(out, *extra):
    return subprocess.run([sys.executable, "scripts/hailo_calib.py", str(out), "--towns", "1005", *extra], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)


def test_frames_are_the_rigs_images_in_rgb_with_their_inputs(tmp_path):
    out = tmp_path / "c.npz"
    r = _calib(out, "--episodes", "9150", "--n", "4", "--per_episode", "4", "--stride", "5")
    assert r.returncode == 0, r.stderr[-2000:]
    z = np.load(out)
    assert z["images"].shape == (4, 2, 160, 320, 3) and z["images"].dtype == np.uint8
    assert list(z["step"]) == [0, 5, 10, 15]
    # the same episode again: the frame of step 10, drawn by the environment itself (BGR)
    sys.path.insert(0, ROOT)
    from keipilot.safety import STAND_CAP, stand_update
    from scripts.hailo_calib import make_env
    env = make_env("wide_narrow", "keisim")
    env.reset(town_seed=1005, episode_seed=9150)
    stand = STAND_CAP
    for step in range(11):
        stand = stand_update(stand, float(env.world.ego.v), env.cfg.dt * env.cfg.action_repeat)
        if step == 10:
            env.cfg.render_rgb = True
            obs = env._obs()
            break
        env.step(env.expert_action())
    for k in range(2):
        assert np.array_equal(z["images"][2, k], obs["rgbs"][k][:, :, ::-1])
    assert z["command"][2] == obs["command"] and np.allclose(z["target_point"][2], obs["target_point"])
    assert np.isclose(z["speed"][2], obs["speed"]) and np.isclose(z["stand_m"][2], stand)
    with open(tmp_path / "c.json") as f:
        meta = json.load(f)
    assert meta["frames"] == 4 and sum(meta["tl_state"].values()) == 4


def test_test_suite_routes_are_refused(tmp_path):
    r = subprocess.run([sys.executable, "scripts/hailo_calib.py", str(tmp_path / "t.npz"), "--towns", "1002",
                        "--episodes", "9001"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "test-suite" in r.stderr
    assert not (tmp_path / "t.npz").exists()


def test_normalize_is_the_graphs_preprocessing():
    sys.path.insert(0, ROOT)
    from keipilot.hailo_agent import MEAN, STD, normalize
    from keipilot.onnx_agent import bgr_to_input
    rng = np.random.default_rng(0)
    rgb = [rng.integers(0, 256, (160, 320, 3), dtype=np.uint8) for _ in range(2)]
    x = bgr_to_input([im[:, :, ::-1] for im in rgb])[0]          # what OnnxAgent gives the graph (RGB 0..255)
    ref = ((x / np.float32(255.0)) - MEAN.reshape(1, 3, 1, 1)) / STD.reshape(1, 3, 1, 1)   # /Div, /Sub, /Div_1
    assert np.array_equal(normalize(rgb), ref)
    assert np.allclose(MEAN, [0.485, 0.456, 0.406]) and np.allclose(STD, [0.229, 0.224, 0.225])
