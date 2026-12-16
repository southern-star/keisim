"""keipilot/telemetry.py (docs/raspi.md): what the Pi's server publishes for a display changes nothing the PC gets and
never holds the server up. A stand-in agent (the real follower and safety layers, a made-up plan) needs only pyzmq;
the released Mc is run too where its ONNX file is (KEIPILOT_MC_ONNX)."""
import json
import math
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

zmq = pytest.importorskip("zmq")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from keipilot import remote as rm  # noqa: E402
from keipilot import telemetry as tm  # noqa: E402
from keipilot.safety import STAND_CAP, BrakeHold, RedHold, YieldHold, apply_safety, stand_update  # noqa: E402
from keisim.control import PlanFollower  # noqa: E402

MC_ONNX = os.environ.get("KEIPILOT_MC_ONNX", os.path.join(ROOT, "runs", "keipilot_mc.onnx"))
MC_SAFETY = dict(brake_hold=True, red_hold=True, start_hold=True, yield_hold=(4, 1, 3.5, 4, 0.5, 0.5, 10))
HW = (4, 6)


class StandIn:
    """OnnxAgent's face with a plan made from the request's speed and seeded noise."""

    def __init__(self):
        self.model = SimpleNamespace(n_cams=2, image_hw=HW)
        self.follower = PlanFollower()
        self.set_safety()
        self.reset()

    def set_safety(self, brake_hold=False, red_hold=False, yield_hold=None, start_hold=False):
        self.hold = BrakeHold() if brake_hold else None
        self.red_hold = RedHold(start=start_hold) if red_hold or start_hold else None
        self.yield_hold = YieldHold(*yield_hold) if yield_hold else None
        self.safety = {"brake_hold": brake_hold, "red_hold": red_hold, "start_hold": start_hold,
                       "yield_hold": yield_hold}

    def info(self):
        return {"model": "stand_in.onnx", "n_cams": 2}

    def reset(self):
        self.follower.reset()
        for layer in (self.hold, self.yield_hold):
            if layer:
                layer.reset()
        self.stand_m, self.rng = STAND_CAP, np.random.default_rng(0)

    def act(self, imgs, command, tp, speed, dt, with_seg=False, route=None, goal_d=None, ms=None):
        self.stand_m = stand_update(self.stand_m, speed, dt)
        p = _plan(self.rng)
        apply_safety(p, speed, dt, command, self.stand_m, self.hold, self.red_hold, self.yield_hold)
        ms.update(pre=1.0, infer=2.0, post=0.5)
        return self.follower(p["path"], p["target_speed"], speed, dt), p


def _plan(rng):
    tl = rng.dirichlet(np.full(5, 0.3)).astype(np.float32)
    y = rng.normal(0, 0.3)
    return {"path": np.stack([np.linspace(2, 20, 10), y * np.linspace(0, 1, 10) ** 2], 1).astype(np.float32),
            "target_speed": float(rng.uniform(0, 10)), "speed_probs": np.full(8, 0.125, np.float32),
            "tl": int(tl.argmax()), "tl_probs": tl, "yield_tta": float(rng.uniform(0, 10))}


def _requests(n, hw=HW):
    """configure, reset, n acts (one of them refused) and bye, as a PC packs them."""
    rng = np.random.default_rng(3)
    yield {"op": "configure", **{**MC_SAFETY, "yield_hold": list(MC_SAFETY["yield_hold"])}}, []
    yield {"op": "reset", "episode": "1000:9000"}, []
    for i in range(n):
        desc, frames = rm.encode_imgs([rng.integers(0, 256, (*hw, 3), dtype=np.uint8) for _ in range(2)])
        head = {"op": "act", "seq": i, "t_sim": i * 0.1, "dt": 0.1, "command": i % 3, "target_point": [15.0, 0.5],
                # stands, moves off, drives: each layer has its moments
                "speed": 0.0 if i % 20 < 4 else float(rng.uniform(0, 3 if i % 20 < 12 else 9)), "route_pts": [[5.0 * k, 0.0] for k in range(1, 9)], "goal_d": None,
                "imgs": desc}
        if i == n // 2:
            yield {**head, "seq": i + 5}, frames
        yield head, frames
    yield {"op": "bye"}, []


class _Serving:
    """serve() in a thread with (or without) a Publisher, as scripts/pi_server.py runs it, over inproc."""

    def __init__(self, agent, telemetry):
        self.ctx = zmq.Context()
        self.server = rm.AgentServer(agent)
        self.pub = tm.Publisher("inproc://tele", ctx=self.ctx).attach(self.server) if telemetry else None
        self._stop = False
        self.thread = threading.Thread(target=rm.serve, args=(self.server, "inproc://req", lambda: self._stop, 20),
                                       kwargs={"ctx": self.ctx, "after_reply": self.pub and self.pub.step}, daemon=True)
        self.thread.start()
        self.req = self.ctx.socket(zmq.REQ)
        self.req.setsockopt(zmq.LINGER, 0)
        self.req.connect("inproc://req")

    def subscribe(self):
        s = self.ctx.socket(zmq.SUB)
        s.setsockopt(zmq.LINGER, 0)
        s.setsockopt(zmq.SUBSCRIBE, b"")
        s.connect("inproc://tele")
        time.sleep(0.1)
        return s

    def ask(self, head, frames=()):
        self.req.send_multipart(rm.pack({"v": rm.PROTO, **head}, frames))
        assert self.req.poll(20000), "the server stopped answering"
        return self.req.recv_multipart()

    def close(self):
        self._stop = True
        self.thread.join(10)
        assert not self.thread.is_alive()
        self.server.on_health = None
        self.req.close()
        if self.pub:
            self.pub.close()


def _untimed(reply):
    """A reply's frames without what a clock decides: the times' values and the once-a-second health."""
    head = json.loads(reply[0])
    head.pop("health", None)
    if "ms" in head:
        head["ms"] = list(head["ms"])
    return [json.dumps(head).encode(), *reply[1:]]


def _same_replies(make_agent, n, hw=HW):
    off, on = _Serving(make_agent(), False), _Serving(make_agent(), True)
    sub = on.subscribe()
    got = []
    try:
        for head, frames in _requests(n, hw):
            a, b = off.ask(head, frames), on.ask(head, frames)
            assert _untimed(a) == _untimed(b), head["op"]
            assert b"held" not in b[0]                      # protocol v1 as it was
            if head["op"] == "act" and json.loads(b[0])["ok"]:
                m = json.loads(_next(sub, "step"))
                got.append((head, json.loads(b[0]), m))
    finally:
        sub.close()
        off.close()
        on.close()
    assert len(got) == n and on.pub.failed == 0
    return got


def _next(sub, kind, timeout=5000):
    while sub.poll(timeout):
        m = sub.recv()
        if json.loads(m)["type"] == kind:
            return m
    raise AssertionError(f"no {kind} message")


def test_the_replies_are_the_same_and_each_act_is_published():
    got = _same_replies(StandIn, 400)
    for head, r, m in got:
        assert m["v"] == 1 and m["episode"] == "1000:9000" and abs(time.time() - m["t"]) < 60
        for k in ("seq", "t_sim", "dt", "speed", "command", "target_point"):
            assert m[k] == head[k]
        for k in ("path", "target_speed", "target_speed_raw", "tl", "tl_probs", "yield_tta", "stand_m", "ms"):
            assert m[k] == r[k], k
        assert [m["steer"], m["throttle"], m["brake"]] == r["action"]
        assert any(m["held"].values()) == (m["target_speed"] < m["target_speed_raw"])
    assert all(any(m["held"][k] for _, _, m in got) for k in ("brake", "red", "yield"))     # each layer took part


def test_the_same_with_the_released_mc():
    pytest.importorskip("onnxruntime")
    if not os.path.exists(MC_ONNX):
        pytest.skip(f"{MC_ONNX} is not here (the released weights)")
    from keipilot.onnx_agent import OnnxAgent
    _same_replies(lambda: OnnxAgent(MC_ONNX, threads=2), 8, (160, 320))


def test_held_leaves_the_safety_layers_arithmetic_alone():
    """apply_safety against its formula before `held` (docs: PROGRESS.md D1), over random plans and speeds."""
    def before(p, speed, dt, command, stand_m, hold, red, yh):
        raw = p["target_speed"]
        t = hold(raw, speed, dt)
        t = min(t, red(raw, speed, p["tl_probs"], command))
        return min(t, yh(raw, speed, p["yield_tta"], dt, p["tl_probs"], stand_m))

    def layers():
        return BrakeHold(), RedHold(start=True), YieldHold(*MC_SAFETY["yield_hold"])

    rng, a, b, seen = np.random.default_rng(1), layers(), layers(), set()
    for i in range(5000):
        p = _plan(rng)
        speed, stand = float(rng.uniform(0, 3 if i % 2 else 10)), float(rng.uniform(0, 10))
        raw = p["target_speed"]
        want = before(dict(p), speed, 0.1, i % 3, stand, *a)
        apply_safety(p, speed, 0.1, i % 3, stand, *b)
        assert p["target_speed"] == want and p["target_speed_raw"] == raw
        assert any(p["held"].values()) == (want < raw)
        seen |= {k for k, v in p["held"].items() if v}
    assert seen == {"brake", "red", "yield"}
    p = _plan(rng)
    apply_safety(p, 5.0, 0.1, 1, 10.0)                      # no layers: nothing held, no target_speed_raw
    assert p["held"] == {"brake": False, "red": False, "yield": False} and "target_speed_raw" not in p


@pytest.mark.parametrize("reader", ["none", "never reads"])
def test_nobody_taking_the_messages_never_holds_the_server(reader):
    s = _Serving(StandIn(), True)
    took = []
    step = s.pub.step
    sub = s.subscribe() if reader == "never reads" else None
    try:
        real = s.pub._send

        def timed(make):
            t = time.perf_counter()
            real(make)
            took.append(time.perf_counter() - t)

        s.pub._send = timed
        assert step.__self__ is s.pub
        n = sum(1 for head, frames in _requests(3000) if s.ask(head, frames))
        assert n == 3004 and s.pub.failed == 0
        assert len(took) >= 3000 and np.median(took) < 0.002
    finally:
        if sub:
            sub.close()
        s.close()


def test_a_telemetry_that_breaks_leaves_the_server_answering():
    s = _Serving(StandIn(), True)
    said = []
    s.pub.log = said.append
    try:
        s.pub._sock.close()                                 # every send from here on raises
        for head, frames in _requests(20):
            s.ask(head, frames)
        assert s.pub.failed >= 20 and len(said) == 1
    finally:
        s.close()


def test_status_once_a_second_says_what_the_server_is_at(monkeypatch):
    monkeypatch.setattr(rm.AgentServer, "HEALTH_EVERY", 0.05)
    s = _Serving(StandIn(), True)
    sub = s.subscribe()
    try:
        def after(*heads):
            for h in heads:
                s.ask(h)
            t = time.time()
            while True:
                m = json.loads(_next(sub, "status"))
                if m["t"] > t:
                    return m

        m = after()
        assert m["state"] == "idle" and m["episode"] is None and m["model"] == "stand_in" and m["backend"] == "onnx"
        assert m["n_cams"] == 2 and m["code"] == rm.code_sha256() and set(m["health"]) >= {"temp_c", "throttled"}
        m = after({"op": "configure", "brake_hold": True}, {"op": "reset", "episode": "1001:9002"})
        assert m["state"] == "episode" and m["episode"] == "1001:9002" and m["safety"]["brake_hold"] is True
        assert after({"op": "bye"})["state"] == "idle"
    finally:
        sub.close()
        s.close()


def test_the_wheels_angle():
    """Full steer: 34.4 deg at the tyres; left (positive) turns the drawn wheel anticlockwise (CSS: negative)."""
    assert tm.tyre_deg(1.0) == pytest.approx(math.degrees(0.6))
    assert tm.wheel_css_deg(1.0, 15) == pytest.approx(-515.66, abs=0.01)
    assert tm.wheel_css_deg(-0.5, 15) == pytest.approx(257.83, abs=0.01)
    assert tm.wheel_css_deg(1.0) == pytest.approx(-450.0)   # the default: KeiView's wheel (web/src/pilot.js)
    f = PlanFollower()
    left = np.stack([np.linspace(2, 20, 10), np.linspace(0, 3, 10)], 1)
    assert f(left, 5.0, 5.0, 0.1)[0] > 0                    # a path to the left gives a positive steer
