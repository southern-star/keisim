"""keipilot/remote.py and scripts/pi_server.py's protocol v1 (docs/raspi.md M3), on this machine: the server's replies
are OnnxAgent.act's own, refused requests leave it serving, the PC's RemoteAgent and ShadowAgent over loopback TCP,
the timeout, and evaluate.py --agent remote end to end.

Needs onnxruntime and pyzmq (uv sync --extra pi) and the released ONNX files in runs/ (KEIPILOT_ONNX /
KEIPILOT_MC_ONNX), else the tests that need them skip.
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from keipilot import remote as rm  # noqa: E402

ONNX = os.environ.get("KEIPILOT_ONNX", os.path.join(ROOT, "runs", "keipilot.onnx"))
MC_ONNX = os.environ.get("KEIPILOT_MC_ONNX", os.path.join(ROOT, "runs", "keipilot_mc.onnx"))
MC_SAFETY = dict(brake_hold=True, red_hold=True, start_hold=True, yield_hold=(4, 1, 3.5, 4, 0.5, 0.5, 10))


def _need(path):
    pytest.importorskip("onnxruntime")
    if not os.path.exists(path):
        pytest.skip(f"{path} is not here (the released weights)")
    return path


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Server:
    """pi_server.py's loop in a thread on a loopback port."""

    def __init__(self, onnx, threads=2):
        from keipilot.onnx_agent import OnnxAgent
        self.addr = f"tcp://127.0.0.1:{_free_port()}"
        self.server = rm.AgentServer(OnnxAgent(onnx, threads=threads))
        self._stop = False
        self.thread = threading.Thread(target=rm.serve, args=(self.server, self.addr, lambda: self._stop, 50),
                                       daemon=True)
        self.thread.start()

    def close(self):
        self._stop = True
        self.thread.join(5)


def _req(server, head, frames=()):
    reply = server.handle(rm.pack({"v": rm.PROTO, **head}, frames))
    return json.loads(reply[0]), reply[1:]


def _obs(n, seed=0):
    rng = np.random.default_rng(seed)
    imgs = [rng.integers(0, 256, (160, 320, 3), dtype=np.uint8) for _ in range(n)]
    return imgs[0] if n == 1 else imgs


def test_images_and_numbers_survive_the_message():
    """BGR stays BGR (no copy turns it round), the frame sizes are checked, float32 values come back exactly."""
    imgs = _obs(2)
    desc, frames = rm.encode_imgs(imgs)
    assert desc == [{"h": 160, "w": 320, "enc": "raw", "order": "bgr"}] * 2
    back = rm.decode_imgs(json.loads(json.dumps(desc)), [bytes(f) for f in frames])
    assert all(np.array_equal(a, b) for a, b in zip(imgs, back))
    with pytest.raises(ValueError):
        rm.decode_imgs(desc, [bytes(frames[0])])                       # one frame short
    with pytest.raises(ValueError):
        rm.decode_imgs([{"h": 160, "w": 321}], [bytes(frames[0])])     # the wrong size
    x = np.random.default_rng(1).normal(0, 30, 1000).astype(np.float32)
    y = np.asarray(json.loads(json.dumps(rm.jsonable(x))), np.float32)
    assert np.array_equal(x, y)
    assert rm.jsonable({"g": float("inf"), "a": np.float32(1.5)}) == {"g": None, "a": 1.5}


def test_server_replies_are_the_agents_own_and_refusals_keep_it_serving():
    """hello / configure / reset / act through AgentServer.handle against an OnnxAgent with the same safety layers:
    the same action, path and stand_m at every step. Bad requests get ok false and change nothing."""
    from keipilot.onnx_agent import OnnxAgent
    onnx = _need(ONNX)
    srv = rm.AgentServer(OnnxAgent(onnx, threads=2))
    ref = OnnxAgent(onnx, threads=2, brake_hold=True, red_hold=True)
    h, _ = _req(srv, {"op": "hello"})
    assert h["ok"] and h["v"] == 1 and h["n_cams"] == 1 and h["sha256"] == ref.sha256 and h["code"]
    c, _ = _req(srv, {"op": "configure", "brake_hold": True, "red_hold": True, "yield_hold": None})
    assert c == {"ok": True, "brake_hold": True, "red_hold": True, "start_hold": False, "yield_hold": None}
    r, _ = _req(srv, {"op": "act", "seq": 0})
    assert not r["ok"] and "before reset" in r["error"]
    assert _req(srv, {"op": "reset", "episode": "1:2"})[0] == {"ok": True}
    ref.reset()
    img = _obs(1)
    desc, frames = rm.encode_imgs(img)
    base = {"op": "act", "t_sim": 0.0, "dt": 0.1, "command": 1, "target_point": [12.0, 0.5], "route_pts": None,
            "goal_d": None, "imgs": desc}
    for seq, v in enumerate([0.0, 2.0, 4.5, 4.0]):
        r, extra = _req(srv, {**base, "seq": seq, "speed": v, "with_seg": seq == 0}, frames)
        a, p = ref.act(img, 1, (12.0, 0.5), v, 0.1, with_seg=seq == 0)
        assert r["ok"] and r["seq"] == seq
        assert np.array_equal(np.asarray(r["action"]), a)
        assert np.array_equal(np.asarray(r["path"], np.float32), p["path"])
        assert r["target_speed"] == p["target_speed"] and r["stand_m"] == ref.stand_m
        assert set(r["ms"]) == {"pre", "infer", "post", "total"} and r["ms"]["total"] >= r["ms"]["infer"]
        if seq == 0:
            assert "health" in r and np.array_equal(np.frombuffer(extra[0], np.uint8).reshape(40, 80), p["seg"])
        # refusals between the steps: none of them moves the agent or the seq
        for bad_head, bad_frames in [({**base, "seq": seq + 5, "speed": v}, frames),      # a skipped seq
                                     ({**base, "seq": seq + 1, "speed": v}, frames * 2),  # two images for one camera
                                     ({**base, "seq": seq + 1, "speed": v,
                                       "imgs": [{"h": 80, "w": 160}]}, [bytes(80 * 160 * 3)]),   # the wrong size
                                     ({"op": "fly"}, ()), ({**base, "seq": seq + 1}, frames)]:   # no speed
            b, _ = _req(srv, bad_head, bad_frames)
            assert not b["ok"] and b["error"]
    bad = srv.handle([b"not json"])
    assert json.loads(bad[0])["ok"] is False
    assert _req(srv, {"op": "bye"})[0] == {"ok": True}
    assert not _req(srv, {"op": "act", **base, "seq": 4, "speed": 0.0}, frames)[0]["ok"]     # bye ends the episode


def test_remote_agent_and_shadow_over_loopback_in_the_loop():
    """Mc with its safety layers on a server thread, RemoteAgent + ShadowAgent driving KeiSim for 40 steps (the Pi's
    action drives): the same machine and file, so the shadow's differences are 0; the seg, the times, a second
    episode after reset."""
    pytest.importorskip("zmq")
    onnx = _need(MC_ONNX)
    from keisim.config import EnvConfig, set_camera_rig
    from keisim.env import KeiEnv
    srv = _Server(onnx)
    try:
        agent = rm.ShadowAgent(rm.RemoteAgent(srv.addr, **MC_SAFETY), onnx, threads=2)
        assert agent.safety["yield_hold"] == [4.0, 1.0, 3.5, 4.0, 0.5, 0.5, 10.0]
        assert agent.model.n_cams == 2 and agent.model.route_input is False
        cfg = set_camera_rig(EnvConfig(), "wide_narrow")
        cfg.render_seg = False
        env = KeiEnv(cfg)
        dt = cfg.dt * cfg.action_repeat
        for episode in (9000, 9001):
            obs = env.reset(town_seed=1000, episode_seed=episode)
            agent.reset(f"1000:{episode}")
            for i in range(20):
                action, p = agent.act(obs["rgbs"], obs["command"], obs["target_point"], env.world.ego.v, dt,
                                      with_seg=i == 0, route=obs["route_pts"], goal_d=obs["goal_d"])
                if i == 0:
                    assert p["seg"].shape == (40, 80)
                obs, _, done, _ = env.step(action)
            s = agent.summary()
            assert s["steps"] == 20 and s["within"] == 20 and s["path_max"] == 0 and s["action_max"] == 0, s
            t = agent.timing_summary()
            assert t["steps"] == 20 and t["rtt"]["median"] >= t["pi_total"]["median"] > 0
        agent.close()
    finally:
        srv.close()


def test_no_answer_times_out_and_the_socket_is_made_again():
    pytest.importorskip("zmq")
    addr = f"tcp://127.0.0.1:{_free_port()}"           # nobody there
    t0 = time.time()
    with pytest.raises(rm.RemoteError, match="no answer"):
        rm.RemoteAgent(addr, timeout=0.3)
    assert time.time() - t0 < 3


def test_evaluate_refuses_remote_without_what_it_needs():
    """--workers 2, no --rig, --shadow without --onnx, --shadow without remote: errors before anything starts."""
    cases = [["--agent", "remote", "--remote", "tcp://127.0.0.1:9", "--rig", "front", "--workers", "2"],
             ["--agent", "remote", "--remote", "tcp://127.0.0.1:9"],
             ["--agent", "remote", "--remote", "tcp://127.0.0.1:9", "--rig", "front", "--shadow"],
             ["--agent", "expert", "--shadow"]]
    for argv in cases:
        r = subprocess.run([sys.executable, "scripts/evaluate.py", *argv], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=120)
        assert r.returncode == 2 and "error" in r.stderr, (argv, r.stderr[-500:])


def test_evaluate_drives_a_route_through_the_server(tmp_path):
    """evaluate.py --agent remote --shadow on a server thread (v0.10, 60 steps of the first test route): the result
    has the link's times and a shadow with no differences, and one worker."""
    pytest.importorskip("zmq")
    onnx = _need(ONNX)
    srv = _Server(onnx)
    out = tmp_path / "remote.json"
    try:
        r = subprocess.run([sys.executable, "scripts/evaluate.py", "--agent", "remote", "--remote", srv.addr,
                            "--rig", "front", "--brake_hold", "--red_hold", "--shadow", "--onnx", onnx,
                            "--onnx_threads", "2", "--only", "1000:9000", "--max_steps", "60", "--out", str(out)],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    finally:
        srv.close()
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(out.read_text())
    m = res["results"][0]
    assert m["steps"] == 60 and m["remote"]["steps"] == 60
    assert m["shadow"]["within"] == 60 and m["shadow"]["path_max"] == 0
    s = res["summary"]
    assert s["remote"]["model"] == "keipilot.onnx" and s["shadow"]["within_ratio"] == 1.0
    assert res["args"]["workers"] == 1
