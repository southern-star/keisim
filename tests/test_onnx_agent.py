"""keipilot/onnx_agent.py and keipilot/safety.py: KeiPilot without torch (docs/raspi.md, M1).

The closed-loop parity tests need the released weights in runs/ (gh release download v0.10.0 -p keipilot.pt
-p keipilot.onnx; v0.13.0 -p keipilot_mc.pt -p keipilot_mc.onnx; or the paths in KEIPILOT_PT / KEIPILOT_ONNX /
KEIPILOT_MC_PT / KEIPILOT_MC_ONNX) and onnxruntime (uv sync --extra pi), else they skip.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODELS = {      # name: (checkpoint, ONNX file, rig, the safety layers as README 5 evaluates them)
    "v0.10": (os.environ.get("KEIPILOT_PT", os.path.join(ROOT, "runs", "keipilot.pt")),
              os.environ.get("KEIPILOT_ONNX", os.path.join(ROOT, "runs", "keipilot.onnx")), "front",
              dict(brake_hold=True, red_hold=True)),
    "mc": (os.environ.get("KEIPILOT_MC_PT", os.path.join(ROOT, "runs", "keipilot_mc.pt")),
           os.environ.get("KEIPILOT_MC_ONNX", os.path.join(ROOT, "runs", "keipilot_mc.onnx")), "wide_narrow",
           dict(brake_hold=True, red_hold=True, start_hold=True, yield_hold=(4, 1, 3.5, 4, 0.5, 0.5, 10))),
}


def test_safety_and_onnx_agent_import_without_torch():
    """The Pi has no torch: keipilot.safety and keipilot.onnx_agent must not pull it in (a fresh interpreter, as
    this one has torch loaded by other tests)."""
    code = ("import sys; import keipilot.safety, keipilot.onnx_agent; "
            "bad = [m for m in ('torch', 'torchvision') if m in sys.modules]; "
            "assert not bad, bad; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_the_moved_names_are_the_same_objects():
    """keipilot.agent and keipilot.data still give the safety layers and stand_update (every import works)."""
    pytest.importorskip("torch")
    from keipilot import agent, data, safety
    assert agent.BrakeHold is safety.BrakeHold and agent.RedHold is safety.RedHold
    assert agent.YieldHold is safety.YieldHold and agent.STAND_CAP == safety.STAND_CAP == 10.0
    assert data.stand_update is safety.stand_update and data.STAND_V == safety.STAND_V
    assert data.STAND_CAP == safety.STAND_CAP


def test_numpy_features_match_the_models():
    """encode_cond / encode_speed / encode_mem / encode_route and decode_speed in numpy give KeiPilot's values."""
    torch = pytest.importorskip("torch")
    from keipilot import model as km
    from keipilot import onnx_agent as oa
    from keisim.config import ROUTE_PTS

    assert oa.N_CMD == km.N_CMD and oa.GOAL_FAR == km.GOAL_FAR
    assert np.array_equal(oa.SPEED_BINS, km.SPEED_BINS.numpy())
    rng = np.random.default_rng(0)
    B = 256
    cmd = rng.integers(0, 3, B)
    tp = rng.normal(0, 40, (B, 2)).astype(np.float32)
    tp[:4] = [[0.0, 0.0], [150.0, -200.0], [-30.0, 0.0], [0.0, 5.0]]       # the origin, clamping, behind, abeam
    v = rng.uniform(-1, 25, B).astype(np.float32)
    m = rng.uniform(-1, 12, B).astype(np.float32)
    pts = rng.normal(0, 60, (B, ROUTE_PTS, 2)).astype(np.float32)
    gd = rng.uniform(0, 150, B).astype(np.float32)
    gd[:3] = [np.inf, 0.0, km.GOAL_FAR]
    T = torch.from_numpy
    pairs = [(oa.encode_cond(cmd, tp), km.KeiPilot.encode_cond(T(cmd), T(tp))),
             (oa.encode_speed(v), km.KeiPilot.encode_speed(T(v))),
             (oa.encode_mem(m), km.KeiPilot.encode_mem(T(m))),
             (oa.encode_route(pts, gd), km.KeiPilot.encode_route(T(pts), T(gd)))]
    for a, b in pairs:
        assert a.dtype == np.float32 and a.shape == tuple(b.shape)
        assert np.abs(a - b.numpy()).max() <= 1e-6
    logits = rng.normal(0, 3, (B, 12)).astype(np.float32)
    logits[:8, 0] += 6.0                            # some over the stop threshold
    holder = torch.nn.Module()
    holder.register_buffer("speed_bins", km.SPEED_BINS.clone())
    tv, tp_ = km.KeiPilot.decode_speed(holder, T(logits))
    nv, np_ = oa.decode_speed(tp_.numpy())         # the graph gives the softmax, not the logits
    # the sum over the bins rounds in another order: within 1e-6 relative (2 float32 steps at 8 m/s, where one
    # step is 9.5e-7 m/s), and the same stops
    assert np.allclose(nv, tv.numpy(), rtol=1e-6, atol=1e-6) and np.array_equal(nv == 0, tv.numpy() == 0)
    assert (nv == 0).sum() >= 8


def _files(name):
    pt, onnx, rig, safety = MODELS[name]
    pytest.importorskip("onnxruntime")
    if not (os.path.exists(pt) and os.path.exists(onnx)):
        pytest.skip(f"{pt} or {onnx} is not here (the released weights; see the module's docstring)")
    return pt, onnx, rig, safety


@pytest.mark.parametrize("name", list(MODELS))
def test_onnx_agent_follows_the_pytorch_agent_in_the_loop(name):
    """The same observations (the expert drives the first test-suite route, KeiSim renderer) through KeiPilotAgent
    (CPU, float32) and OnnxAgent, both with the model's safety layers: the paths within 1 cm and the model's own
    target speeds within 0.05 m/s at every step (docs/raspi.md M1; the browser's ONNX was within 5 mm)."""
    pytest.importorskip("torch")
    pt, onnx, rig, safety = _files(name)
    from keipilot.agent import KeiPilotAgent
    from keipilot.onnx_agent import OnnxAgent
    from keisim.config import EnvConfig, set_camera_rig
    from keisim.env import KeiEnv
    from scripts.evaluate import SUITES

    a = KeiPilotAgent(pt, device="cpu", **safety)
    b = OnnxAgent(onnx, threads=2, **safety)
    assert b.model.n_cams == a.model.n_cams and b.model.mem_input == a.model.mem_input
    cfg = set_camera_rig(EnvConfig(), rig)
    cfg.render_seg = False
    env = KeiEnv(cfg)
    town, ep = SUITES["test"][0]
    obs = env.reset(town_seed=town, episode_seed=ep)
    a.reset()
    b.reset()
    dt = cfg.dt * cfg.action_repeat
    d_path, d_raw, d_act = [], [], []
    for _ in range(80):
        v = env.world.ego.v
        x = obs.get("rgbs", obs["rgb"])
        act_a, pa = a.act(x, obs["command"], obs["target_point"], v, dt, route=obs["route_pts"], goal_d=obs["goal_d"])
        act_b, pb = b.act(x, obs["command"], obs["target_point"], v, dt, route=obs["route_pts"], goal_d=obs["goal_d"])
        assert a.stand_m == b.stand_m
        d_path.append(float(np.abs(pa["path"] - pb["path"]).max()))
        d_raw.append(abs(pa["target_speed_raw"] - pb["target_speed_raw"]))
        d_act.append(float(np.abs(np.asarray(act_a) - np.asarray(act_b)).max()))
        obs, _, done, _ = env.step(env.expert_action())       # the expert drives: both see the same frames
        if done:
            break
    print(f"{name}: {len(d_path)} steps, path max {max(d_path) * 1000:.2f} mm, target_speed_raw max {max(d_raw):.4f} "
          f"m/s, action max {max(d_act):.4f}")
    assert max(d_path) < 0.01, d_path
    assert max(d_raw) < 0.05, d_raw


def test_onnx_agent_refuses_what_its_model_cannot_do():
    """No yield_tta output: no YieldHold (as KeiPilotAgent). The wrong number of images: an error."""
    _, onnx, _, _ = _files("v0.10")
    from keipilot.onnx_agent import OnnxAgent, onnx_n_cams
    assert onnx_n_cams(onnx) == 1
    with pytest.raises(ValueError):
        OnnxAgent(onnx, yield_hold=True)
    b = OnnxAgent(onnx, brake_hold=True, red_hold=True)
    img = np.zeros((160, 320, 3), np.uint8)
    with pytest.raises(ValueError):
        b.act([img, img], 1, (10.0, 0.0), 0.0, 0.1)
    action, p = b.act(img, 1, (10.0, 0.0), 0.0, 0.1, with_seg=True)
    assert np.isfinite(action).all() and p["seg"].shape == (40, 80) and p["tl_probs"].shape == (4,)
    assert b.stand_m == 0.0                 # standing: stand_update counted before the model (KeiPilotAgent's order)
    b.reset()
    assert b.stand_m == 10.0
