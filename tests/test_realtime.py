"""--realtime (keipilot/realtime.py, docs/raspi.md M5): the agent on a thread of its own, the car on the wall clock."""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from keipilot.realtime import BRAKE, RealtimeClock, RealtimeLink

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX = os.environ.get("KEIPILOT_ONNX", os.path.join(ROOT, "runs", "keipilot.onnx"))


class SlowAgent:
    """Takes `busy` s per act(); its action carries the speed it was given (to tell which observation it answers)."""

    def __init__(self, busy):
        self.busy, self.calls = busy, []

    def act(self, imgs, command, target_point, speed, dt, with_seg=False, route=None, goal_d=None):
        self.calls.append((speed, dt, int(imgs[0, 0, 0])))
        time.sleep(self.busy)
        return np.array([speed, 0.0, 0.0]), {"tl": 0, "target_speed": speed}


def _run(busy, period, ticks):
    agent = SlowAgent(busy)
    clock = RealtimeClock(RealtimeLink(agent, dt=0.1), period)
    got = []
    for k in range(ticks):
        t = time.perf_counter()
        img = np.full((4, 4, 3), k % 256, np.uint8)
        clock.link.submit(k, img, 0, np.zeros(2), float(k))
        img[:] = 255                         # the simulator draws the next frame into the same array: no matter
        got.append(clock.action(k))
        clock.wait(t)
    clock.link.close()
    return agent, clock, got


def test_a_fast_agent_answers_on_the_next_tick():
    agent, clock, got = _run(busy=0.005, period=0.04, ticks=20)
    assert np.array_equal(got[0][0], BRAKE) and got[0][1] is None          # nothing back yet at the first tick
    assert [a[0][0] for a in got[1:]] == list(range(19))                     # tick k drives on observation k - 1
    s = clock.summary()
    assert s["latency_steps"] == {1: 19} and s["dropped"] == 0 and s["held"] == 0 and s["braked"] == 1
    assert [c[1] for c in agent.calls] == [0.1] * 20                         # dt: the simulated time between them
    assert [c[2] for c in agent.calls] == list(range(20))                    # the images were copied at submit


def test_a_slow_agent_gets_the_newest_observation_and_the_car_holds():
    agent, clock, got = _run(busy=0.09, period=0.04, ticks=40)
    s = clock.summary()
    assert s["dropped"] > 0 and s["held"] > 0                                # observations skipped, actions held
    assert min(s["latency_steps"]) >= 3                                      # 90 ms act, 40 ms ticks
    sent_k = [int(c[0]) for c in agent.calls]
    assert sent_k[0] == 0 and all(b > a + 1 for a, b in zip(sent_k[1:], sent_k[2:]))   # it always takes the newest
    for (k0, _, _), (k1, dt, _) in zip(agent.calls, agent.calls[1:]):
        assert dt == pytest.approx((k1 - k0) * 0.1)                          # the simulated time since the last sent
    applied = [a[0][0] for a in got if a[1] is not None]
    assert applied == sorted(applied)                                        # never an older action after a newer


def test_an_error_on_the_thread_comes_out_in_the_loop():
    class Broken:
        def act(self, *a, **k):
            raise RuntimeError("the Pi is gone")
    link = RealtimeLink(Broken(), dt=0.1)
    link.submit(0, np.zeros((2, 2, 3), np.uint8), 0, np.zeros(2), 0.0)
    link.thread.join(5)
    with pytest.raises(RuntimeError, match="the Pi is gone"):
        link.latest()


def _evaluate(*extra, timeout=600):
    return subprocess.run([sys.executable, "scripts/evaluate.py", *extra], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


@pytest.mark.parametrize("extra", [["--agent", "expert", "--realtime"],
                                   ["--agent", "onnx", "--onnx", ONNX, "--realtime", "--act_delay", "1"],
                                   ["--agent", "onnx", "--onnx", ONNX, "--realtime", "--workers", "2"]])
def test_evaluate_refuses_realtime_without_a_driving_agent_or_with_more(extra):
    r = _evaluate(*extra, "--only", "1000:9000", "--out", os.devnull)
    assert r.returncode == 2 and "--realtime" in r.stderr


def test_demo_refuses_realtime_for_the_expert():
    r = subprocess.run([sys.executable, "scripts/demo.py", "--agent", "expert", "--realtime", "--out", os.devnull],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert r.returncode == 2 and "--realtime" in r.stderr


def test_evaluate_drives_a_route_on_the_wall_clock(tmp_path):
    pytest.importorskip("onnxruntime")
    if not os.path.exists(ONNX):
        pytest.skip(f"{ONNX} is not here (the released weights)")
    out = tmp_path / "rt.json"
    t0 = time.time()
    r = _evaluate("--agent", "onnx", "--onnx", ONNX, "--rig", "front", "--onnx_threads", "2", "--realtime",
                  "--only", "1000:9000", "--max_steps", "40", "--out", str(out))
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(out.read_text())
    rt = d["results"][0]["realtime"]
    assert rt["ticks"] == 40 and rt["braked"] >= 1 and rt["answers"] >= 30
    assert rt["wall_s"] >= 3.9                                               # 40 ticks of 0.1 s on the wall clock
    assert d["args"]["realtime"] is True and d["summary"]["realtime"]["ticks"] == 40
