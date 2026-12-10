"""keipilot/hailo_agent.py HailoAgent (docs/raspi.md "Hailo-8L", H4): OnnxAgent with its session's run split into the
head and the tail.

Anywhere (onnx, onnxruntime, pyzmq and runs/keipilot_mc.onnx, else skips): with the fp32 head standing in for the Hailo
(OnnxHead), HailoAgent's act() is the source ONNX's OnnxAgent.act() exactly, step after step with Mc's safety layers;
over the LAN link (loopback) hello says what it is made of and --shadow runs the source against it.
On the Pi only (hailo_platform and the head HEF, KEIPILOT_HEF, else skips): the Hailo itself, its answers within the H3
gate's bounds of the source's.
  uv run --with onnx pytest tests/test_hailo_agent.py                 (the Linux machine, the PC)
  .venv-hailo/bin/python -m pytest tests/test_hailo_agent.py          (the Pi)"""
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
ONNX = os.environ.get("KEIPILOT_MC_ONNX", os.path.join(ROOT, "runs", "keipilot_mc.onnx"))
HEF = os.environ.get("KEIPILOT_HEF", os.path.join(ROOT, "runs", "hailo", "keipilot_mc_drive_head.hef"))
HAILO_DIR = os.path.join(ROOT, "runs", "hailo")
MC_SAFETY = dict(brake_hold=True, red_hold=True, start_hold=True, yield_hold=(4, 1, 3.5, 4, 0.5, 0.5, 10))


def _run(*args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    """The source, head and tail: runs/hailo's if they are there (the Pi has no onnx package to cut them), else cut
    from the released Mc into a temporary folder."""
    pytest.importorskip("onnxruntime")
    if os.path.exists(os.path.join(HAILO_DIR, "keipilot_mc_drive_split.json")):
        d, stem = HAILO_DIR, "keipilot_mc_drive"
        source = os.path.join(ROOT, "runs", "keipilot_mc_drive.onnx")
    else:
        pytest.importorskip("onnx")
        if not os.path.exists(ONNX):
            pytest.skip(f"{ONNX} is not here (the released Mc weights)")
        d, stem = str(tmp_path_factory.mktemp("hailo_agent")), "mc_drive"
        source = os.path.join(d, "mc_drive.onnx")
        _run("scripts/onnx_drive_only.py", ONNX, source)
        _run("scripts/hailo_split.py", source, "--out_dir", d, "--n_random", "2")
    return {"source": source, "head": os.path.join(d, f"{stem}_head.onnx"),
            "tail": os.path.join(d, f"{stem}_tail.onnx"), "json": os.path.join(d, f"{stem}_split.json")}


def _obs(n_steps=6, seed=0):
    """A few observations: noise images that change a little each step, a straight-on command."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (2, 160, 320, 3), dtype=np.uint8)
    for i in range(n_steps):
        imgs = np.clip(base.astype(int) + rng.integers(-8, 9, base.shape), 0, 255).astype(np.uint8)
        yield list(imgs), 1, np.array([12.0, 0.5 * i], np.float32), 0.8 * i


def _stand_in(split, **kw):
    from keipilot.hailo_agent import HailoAgent, OnnxHead
    return HailoAgent(os.path.join(os.path.dirname(split["tail"]), "none.hef"), split["tail"],
                      head=OnnxHead(split["head"], threads=2), threads=2, **kw)


def test_with_the_fp32_head_it_is_the_source_exactly(split):
    from keipilot.onnx_agent import OnnxAgent
    a, b = _stand_in(split, **MC_SAFETY), OnnxAgent(split["source"], threads=2, **MC_SAFETY)
    a.reset()
    b.reset()
    for x, cmd, tp, v in _obs():
        ms = {}
        aa, pa = a.act(x, cmd, tp, v, 0.1, ms=ms)
        ab, pb = b.act(x, cmd, tp, v, 0.1)
        assert np.array_equal(aa, ab) and np.array_equal(pa["path"], pb["path"])
        assert pa["target_speed"] == pb["target_speed"] and pa["tl"] == pb["tl"]
        assert np.array_equal(pa["tl_probs"], pb["tl_probs"]) and pa["yield_tta"] == pb["yield_tta"]
        assert a.stand_m == b.stand_m
        assert set(ms) == {"pre", "head", "tail", "infer", "post"} and ms["infer"] >= ms["head"] + ms["tail"]


def test_it_refuses_a_tail_that_is_not_the_splits(split, tmp_path):
    from keipilot.hailo_agent import HailoAgent, OnnxHead
    wrong = tmp_path / "x_tail.onnx"
    with open(split["head"], "rb") as f:
        wrong.write_bytes(f.read())
    with open(split["json"]) as f:
        (tmp_path / "x_split.json").write_text(f.read())
    with pytest.raises(ValueError, match="sha256"):
        HailoAgent("none.hef", str(wrong), head=OnnxHead(split["head"]))


def test_over_the_link_hello_says_what_it_is_and_the_shadow_runs_the_source(split):
    pytest.importorskip("zmq")
    from keipilot import remote as rm
    from keipilot.onnx_agent import file_sha256
    agent = _stand_in(split)
    server = rm.AgentServer(agent)
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        addr = f"tcp://127.0.0.1:{s.getsockname()[1]}"
    stop = []
    t = threading.Thread(target=rm.serve, args=(server, addr, lambda: bool(stop), 50), daemon=True)
    t.start()
    try:
        r = rm.RemoteAgent(addr, timeout=10, **MC_SAFETY)
        info = r.info
        assert info["backend"] == "onnx_head" and info["source_sha256"] == file_sha256(split["source"])
        assert info["tail_sha256"] == file_sha256(split["tail"]) and info["inputs"]["imgs"] == [1, 2, 3, 160, 320]
        assert r.model.n_cams == 2 and r.model.image_hw == (160, 320) and r.model.aux_yield
        with pytest.raises(ValueError, match="source_sha256"):
            rm.ShadowAgent(r, split["head"])                       # not the source
        sh = rm.ShadowAgent(r, split["source"], threads=2)
        sh.reset("test:0")
        for x, cmd, tp, v in _obs(4):
            sh.act(x, cmd, tp, v, 0.1)
        s = sh.summary()
        assert s["steps"] == 4 and s["within"] == 4 and s["path_max"] == 0.0 and s["raw_max"] == 0.0
        assert s["tl_agree"] == 4 and s["path_dist"]["max"] == 0.0
        assert set(r.timing_summary()) >= {"pi_head", "pi_tail"}
        r.close()
        # health: the stand-in has no temperature; an agent's own health() joins the Pi's (and one that fails does not)
        assert agent.health() == {} and "hailo_c" not in server._read_health()
        agent.health = lambda: {"hailo_c": 41.5}
        h = server._read_health()
        assert h["hailo_c"] == 41.5 and {"temp_c", "throttled", "arm_mhz"} <= set(h)
        agent.health = lambda: 1 / 0
        assert "hailo_c" not in server._read_health()
    finally:
        stop.append(1)
        t.join(5)


def test_on_the_hailo_it_answers_within_the_h3_bounds(split):
    pytest.importorskip("hailo_platform")
    if not os.path.exists(HEF):
        pytest.skip(f"{HEF} is not here")
    from keipilot.hailo_agent import HailoAgent
    from keipilot.onnx_agent import OnnxAgent
    a = HailoAgent(HEF, split["tail"], threads=4)
    b = OnnxAgent(split["source"], threads=4)
    try:
        info = a.info()
        assert info["backend"] == "hailo" and info["hef_sha256"] and info["source_sha256"]
        t = a.health()["hailo_c"]
        assert t is not None and 0 < t < 125, t
        for x, cmd, tp, v in _obs(4):
            pa, pb = a.plan(x, cmd, tp, speed=v, stand_m=10.0), b.plan(x, cmd, tp, speed=v, stand_m=10.0)
            assert pa["path"].shape == pb["path"].shape and pa["tl_probs"].shape == pb["tl_probs"].shape
            assert float(np.linalg.norm(pa["path"] - pb["path"], axis=-1).max()) < 0.3
            assert abs(pa["target_speed"] - pb["target_speed"]) < 0.5 and pa["tl"] == pb["tl"]
    finally:
        a.close()
