"""The route ahead as a model input and stopping at the destination (navigation P3: KeiEnv.route_input,
reset(stop_at_goal=True), the expert's "goal", collect.py --route_input / --nav_prob, KeiPilot(route_input=True)).
Run: python -m pytest tests/test_route_input.py -q"""
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from keisim.config import ROUTE_PTS, ROUTE_STEP, EnvConfig, town_config  # noqa: E402
from keisim.env import GOAL_PAST, GOAL_TOL, KeiEnv  # noqa: E402
from keisim.geometry import world_to_local  # noqa: E402
from keisim.roadnet import Town  # noqa: E402

LEN = 250.0


@pytest.fixture(scope="module")
def town():
    return Town(1010, town_config("twophase"))


@pytest.fixture(scope="module")
def env():
    cfg = EnvConfig()
    cfg.town = town_config("twophase")
    cfg.render_rgb = cfg.render_seg = False
    return KeiEnv(cfg)


def _reset(env, town, ep, **kw):
    return env.reset(town_seed=town, episode_seed=ep, route_length=LEN, render=False, via_nav=True, **kw)


def test_the_route_ahead_in_the_cars_frame(env, town):
    obs = _reset(env, town, 9990, stop_at_goal=True)
    r = env.route
    pts, goal_d = obs["route_pts"], float(obs["goal_d"])
    assert pts.shape == (ROUTE_PTS, 2) and pts.dtype == np.float32
    assert goal_d == pytest.approx(r.s_end - env.s_ego, abs=1e-3)
    want = world_to_local(r.poly.interp(env.s_ego + ROUTE_STEP * np.arange(1, ROUTE_PTS + 1)), *env.world.ego.pose)
    assert np.allclose(pts, want, atol=1e-3)
    assert np.all(np.diff(np.hypot(*pts.T)) > 0) and 0 < pts[0, 0] <= ROUTE_STEP + 0.1      # ahead, in order
    vp = env.virtual_pose((0.8, 0.05))                       # a displaced camera: the same points in its frame
    pv, gv = env.route_input(vp)
    assert gv == goal_d and np.allclose(pv, world_to_local(r.poly.interp(env.s_ego + ROUTE_STEP * np.arange(1, 11)),
                                                           *vp), atol=1e-3)
    # near the destination the points end at it
    while env.route.s_end - env.s_ego > 2 * ROUTE_STEP:
        obs, _, done, _ = env.step(env.expert_action())
        assert not done
    pts, goal_d = obs["route_pts"], float(obs["goal_d"])
    at_goal = world_to_local(r.poly.interp(r.s_end), *env.world.ego.pose)
    assert goal_d <= 2 * ROUTE_STEP and np.allclose(pts[2:], at_goal, atol=1e-3)
    # without stop_at_goal: no destination to stop at, the points go on past the route's end
    obs = _reset(env, town, 9990)
    assert math.isinf(obs["goal_d"]) and env.stop_at_goal is False
    with pytest.raises(ValueError):
        env.reset(town_seed=town, episode_seed=1, render=False, stop_at_goal=True)      # no destination


def test_the_expert_stops_at_the_destination(env, town):
    _reset(env, town, 9991, stop_at_goal=True)
    done, reasons, v_max = False, set(), 0.0
    while not done:
        _, _, done, info = env.step(env.expert_action())
        reasons.add(env.plan["reason"] if not done else None)
        v_max = max(v_max, env.world.ego.v)
    assert info["status"] == "success" and info["RC"] == 1.0 and "goal" in reasons and v_max > 5.0
    assert env.world.ego.v < 0.1 and abs(env.stop_err) <= 0.5
    # without it, the same trip ends as the car passes the route's end, driving
    _reset(env, town, 9991)
    done = False
    while not done:
        _, _, done, info = env.step(env.expert_action())
    assert info["status"] == "success" and env.world.ego.v > 3.0 and env.stop_err is None
    # a car that does not stop: overshoot, once GOAL_PAST m past it
    _reset(env, town, 9991, stop_at_goal=True)
    done = False
    while not done:
        a = np.array(env.expert_action(), float)
        if env.route.s_end - env.s_ego < 20.0:
            a[1:] = (0.6, 0.0)
        _, _, done, info = env.step(a)
    assert info["status"] == "overshoot" and env.s_ego - env.route.s_end > GOAL_PAST > GOAL_TOL


def test_a_shifted_maps_route_ahead_is_where_the_map_has_it(env, town):
    obs = _reset(env, town, 9992, stop_at_goal=True, nav_map="road", guide="map", map_error="shift=5")
    g = env._guide
    ds = ROUTE_STEP * np.arange(1, ROUTE_PTS + 1)
    shifted = g.route_ahead(ds)
    dense = g.route_ahead(np.arange(-30.0, 90.0, 0.25), true=True)
    line = dense + g.shift(dense)                            # the map's line as the map has it
    assert np.hypot(*(shifted[:, None] - line[None]).transpose(2, 0, 1)).min(1).max() < 0.3     # on it
    step = np.hypot(*np.diff(shifted, axis=0).T)
    assert np.allclose(step, ROUTE_STEP, atol=0.3)           # ROUTE_STEP apart along it (chords of gentle curves)
    assert np.allclose(obs["route_pts"], world_to_local(shifted, *env.world.ego.pose), atol=1e-3)
    assert abs(g.goal_dist(true=True) - (env.route.s_end - env.s_ego)) < 10.0     # the clean map: about the world's
    assert abs(float(obs["goal_d"]) - g.goal_dist()) < 1e-3
    obs = _reset(env, town, 9992, stop_at_goal=True, nav_map="road", guide="map")
    assert np.allclose(obs["route_pts"], world_to_local(env._guide.route_ahead(ds), *env.world.ego.pose), atol=1e-3)
    assert env._guide.u_shift is None


def test_a_route_input_model_starts_as_the_model_without_it():
    import torch

    from keipilot.model import KeiPilot

    torch.manual_seed(0)
    base = KeiPilot(pretrained=False, speed_input=True, mem_input=True).eval()
    rt = KeiPilot(pretrained=False, speed_input=True, mem_input=True, route_input=True).eval()
    missing = rt.load_compatible(base.state_dict())
    assert missing and all(k.startswith("route_") for k in missing)
    img = torch.randint(0, 256, (3, 3, 160, 320), dtype=torch.uint8)
    cmd, tp, v = torch.tensor([0, 1, 2]), torch.tensor([[20.0, 3.0], [15.0, -2.0], [8.0, 0.0]]), torch.tensor([0.0, 3.0, 9.0])
    route = torch.randn(3, ROUTE_PTS, 2) * 20.0
    goal_d = torch.tensor([5.0, math.inf, 1e4])
    with torch.no_grad():
        a = base(img, cmd, tp, with_seg=False, speed=v)
        b = rt(img, cmd, tp, with_seg=False, speed=v, route=route, goal_d=goal_d)
        c = rt(img, cmd, tp, with_seg=False, speed=v)
        d = rt(img, cmd, tp, with_seg=False, speed=v, route=route, route_known=torch.tensor([True, False, True]))
    for k in ("path", "speed_logits", "tl_logits"):
        assert all(torch.allclose(a[k], x[k], atol=1e-5) for x in (b, c, d))
    f = KeiPilot.encode_route(route, goal_d)
    assert f.shape == (3, 2 * ROUTE_PTS + 4) and torch.isfinite(f).all()
    assert torch.equal(f[1, -4:], f[2, -4:]) and f[0, -1] == 1 and f[1, -1] == 0     # inf and far read the same
    # and it learns from the route: a step on a batch moves its encoder
    rt.train()
    out = rt(img, cmd, tp, with_seg=False, speed=v, route=route, goal_d=goal_d)
    out["speed_logits"].sum().backward()
    assert float(rt.route_enc[2].weight.grad.abs().sum()) > 0


def test_collect_records_the_route_and_training_reads_it(tmp_path):
    import torch

    from collect import parse_args, worker
    from keipilot.data import GOAL_NONE, DrivingDataset, load_shards
    from keipilot.model import KeiPilot, compute_loss

    out = str(tmp_path / "nav")
    args = parse_args(["--out", out, "--frames", "240", "--workers", "1", "--shard", "120", "--nav_prob", "1",
                       "--map_guide", "0.5", "--map_error", "shift=3", "--route_input", "1", "--route_min", "60",
                       "--route_max", "80", "--town_style", "twophase", "--seed", "3"])
    assert worker(0, args, 240, out, mp.Value("i", 0)) >= 240
    st = json.load(open(os.path.join(out, "stats_w00.json")))
    assert st["nav_episodes"] >= 1 and st["goal"] > 0
    data, _ = load_shards([out], with_prev=False)
    assert data["route"].shape == (len(data["v"]), ROUTE_PTS, 2) and np.isfinite(data["route"]).all()
    assert np.isfinite(data["goal_d"]).all() and (data["reason"] == 12).any()
    near = data["goal_d"] < 5.0
    # slowing to a stop at the destination (a shifted map's destination is a few m off the true one, where the expert
    # stops)
    assert near.any() and float(np.median(data["speed"][near])) < 2.0
    with pytest.raises(SystemExit):
        parse_args(["--out", out, "--map_guide", "0.5"])                 # map guidance is for the nav episodes
    # with shards without it: unknown
    from test_rig import _labels
    from keipilot.data import ShardWriter
    w = ShardWriter(str(tmp_path / "old"), "expert")
    for i in range(3):
        w.add(np.zeros((160, 320, 3), np.uint8), np.zeros((160, 320), np.uint8), **_labels(i))
    w.flush()
    both, _ = load_shards([out, str(tmp_path / "old")], with_prev=False)
    ds = DrivingDataset(both, np.arange(len(both["v"])), train=True)
    new, old = ds[int(np.argmax(near))], ds[len(both["v"]) - 1]
    assert bool(new["route_known"]) and float(new["goal_d"]) < 5.0
    assert not bool(old["route_known"]) and float(old["goal_d"]) == GOAL_NONE and float(old["route"].abs().sum()) == 0
    batch = torch.utils.data.default_collate([new, old])
    torch.manual_seed(0)
    model = KeiPilot(pretrained=False, speed_input=True, mem_input=True, route_input=True)
    o = model(batch["img"], batch["cmd"], batch["tp"], speed=batch["v"], stand_m=batch["stand_m"],
              route=batch["route"], goal_d=batch["goal_d"], route_known=batch["route_known"])
    loss, logs = compute_loss(model, o, batch)
    loss.backward()
    assert np.isfinite(logs["loss"]) and float(model.route_unknown.grad.abs().sum()) > 0


def test_the_agent_feeds_the_route_to_a_route_input_model(tmp_path, env, town):
    import torch

    from keipilot.agent import KeiPilotAgent
    from keipilot.model import KeiPilot

    cfg = {"speed_input": True, "mem_input": True, "route_input": True}
    torch.manual_seed(0)
    model = KeiPilot(pretrained=False, **cfg)
    with torch.no_grad():                    # an encoder that does something, so the route changes the plan
        model.route_enc[2].weight.normal_(0, 0.5)
    ck = tmp_path / "route.pt"
    torch.save({"model": model.state_dict(), "model_cfg": cfg}, ck)
    agent = KeiPilotAgent(str(ck), device="cpu")
    img = np.random.default_rng(0).integers(0, 256, (160, 320, 3), np.uint8)
    obs = _reset(env, town, 9990, stop_at_goal=True)
    a = agent.plan(img, obs["command"], obs["target_point"], speed=5.0, route=obs["route_pts"], goal_d=obs["goal_d"])
    b = agent.plan(img, obs["command"], obs["target_point"], speed=5.0)
    c = agent.plan(img, obs["command"], obs["target_point"], speed=5.0, route=obs["route_pts"], goal_d=1.0)
    assert not np.allclose(a["path"], b["path"]) and not np.allclose(a["speed_probs"], c["speed_probs"])
    action, _ = agent.act(img, obs["command"], obs["target_point"], 5.0, 0.1, route=obs["route_pts"],
                          goal_d=obs["goal_d"])
    assert np.isfinite(action).all()


def test_a_route_input_model_exports_to_onnx_with_the_route(tmp_path):
    """scripts/export_onnx.py of a route-input model (the browser pilot, web/src/pilot.js): a 'route' input of
    KeiPilot.encode_route's features after the others, and the graph uses it as KeiPilot.forward does (needs onnx and
    onnxruntime)."""
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    import subprocess

    import torch

    from keipilot.model import KeiPilot

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = {"speed_input": True, "route_input": True}           # no memory: route comes right after speed
    torch.manual_seed(0)
    model = KeiPilot(pretrained=False, **cfg).eval()
    with torch.no_grad():
        model.route_enc[2].weight.normal_(0, 0.5)
    ck, dst = tmp_path / "route.pt", str(tmp_path / "route.onnx")
    torch.save({"model": model.state_dict(), "model_cfg": cfg}, ck)
    r = subprocess.run([sys.executable, os.path.join(root, "scripts", "export_onnx.py"), str(ck), dst, "--fp32"],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    s = ort.InferenceSession(dst)
    assert [(i.name, i.shape) for i in s.get_inputs()] == [("img", [1, 3, 160, 320]), ("cond", [1, 7]),
                                                           ("speed", [1, 3]), ("route", [1, 2 * ROUTE_PTS + 4])]
    img = torch.from_numpy(np.random.default_rng(1).integers(0, 256, (1, 3, 160, 320)).astype(np.float32))
    cmd, tp, v = torch.tensor([2]), torch.tensor([[12.0, -6.0]]), torch.tensor([3.0])
    paths = []
    for pts, gd in [(np.stack([np.arange(1, 11) * 5.0, np.zeros(10)], -1), math.inf),
                    (np.stack([np.arange(1, 11) * 2.0, np.arange(1, 11) * 3.0], -1), 4.0)]:
        pts, gd = torch.tensor(pts[None], dtype=torch.float32), torch.tensor([gd])
        out = s.run(None, {"img": img.numpy(), "cond": model.encode_cond(cmd, tp).numpy(),
                           "speed": model.encode_speed(v).numpy(), "route": model.encode_route(pts, gd).numpy()})
        with torch.no_grad():
            ref = model(img, cmd, tp, with_seg=False, speed=v, route=pts, goal_d=gd)
        assert np.abs(out[0] - ref["path"].numpy()).max() < 1e-3
        assert np.abs(out[1] - ref["speed_logits"].softmax(-1).numpy()).max() < 1e-4
        paths.append(out[0])
    assert np.abs(paths[0] - paths[1]).max() > 0.05          # the route is used
