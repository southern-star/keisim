"""What the Pi's server is doing, for a display on the Pi itself (docs/raspi.md; scripts/pi_server.py --telemetry).

A ZeroMQ PUB socket (default tcp://127.0.0.1:5556), one UTF-8 JSON frame a message:

  step    one for each act the server answered, published after its reply has gone to the PC
          {v, type, t, episode, seq, t_sim, dt, speed, command, target_point, steer, throttle, brake, target_speed,
           target_speed_raw, held: {brake, red, yield}, tl, tl_probs, [yield_tta], stand_m, path, ms}
  status  once a second, from the thread that reads the temperatures
          {v, type, t, state: idle | episode, episode, model, backend, n_cams, safety, code, health}

t is the Pi's wall clock (time.time()). The display must never slow the driving: a send does not wait, a message
nobody takes is dropped, and nothing here raises into the server. numpy and pyzmq only.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time

from keisim.vehicle import EgoVehicle

from .remote import code_sha256, jsonable

VERSION = 1
ADDR = "tcp://127.0.0.1:5556"
SNDHWM = 8              # messages kept for a subscriber that does not read; the rest are dropped

# the display's steering wheel (the car has none): full steer turns it this far, as KeiView's does
# (web/src/pilot.js WHEEL_LOCK): 2.5 turns lock to lock
WHEEL_LOCK_DEG = 450.0
WHEEL_RATIO = WHEEL_LOCK_DEG / math.degrees(EgoVehicle.MAX_STEER)


def tyre_deg(steer):
    """The tyres' angle the steer command (-1..1) asks for [deg]; positive: left."""
    return float(steer) * math.degrees(EgoVehicle.MAX_STEER)


def wheel_css_deg(steer, ratio=WHEEL_RATIO):
    """The drawn wheel's rotation for CSS / SVG [deg], clockwise positive: a left steer (positive) is negative."""
    return -tyre_deg(steer) * ratio


def step_message(act, episode, t):
    """The step message of AgentServer.last_act (the request's header, the action, the plan, stand_m, ms)."""
    head, p = act["head"], act["p"]
    steer, throttle, brake = (float(x) for x in act["action"])
    m = {"v": VERSION, "type": "step", "t": t, "episode": episode, "seq": head["seq"], "t_sim": head.get("t_sim"),
         "dt": head["dt"], "speed": head["speed"], "command": head["command"], "target_point": head["target_point"],
         "steer": steer, "throttle": throttle, "brake": brake, "target_speed": p["target_speed"],
         "target_speed_raw": p.get("target_speed_raw", p["target_speed"]),
         "held": p.get("held", {"brake": False, "red": False, "yield": False}),
         "tl": p["tl"], "tl_probs": p["tl_probs"], "stand_m": act["stand_m"], "path": p["path"], "ms": act["ms"]}
    if "yield_tta" in p:
        m["yield_tta"] = p["yield_tta"]
    return m


def status_message(server, about, t):
    """The status message: about (model_about) and what the server is at now."""
    return {"v": VERSION, "type": "status", "t": t, "state": "idle" if server.episode is None else "episode",
            "episode": server.episode, **about, "safety": server.agent.safety, "health": server.latest_health}


def model_about(agent):
    """The parts of a status that stay: the model, where it runs, the code's hash."""
    info = agent.info()
    return {"model": os.path.splitext(info.get("source") or info["model"])[0], "backend": info.get("backend", "onnx"),
            "n_cams": info["n_cams"], "code": code_sha256()}


def encode(msg):
    return json.dumps(jsonable(msg), separators=(",", ":")).encode()


class Publisher:
    """The server's telemetry: attach(server) publishes a status after each reading of the temperatures; step(server)
    is serve()'s after_reply. Neither raises, and neither waits for anyone."""

    def __init__(self, addr=ADDR, ctx=None, log=None):
        import zmq
        self._zmq = zmq
        self.log = log or (lambda *a: None)
        self.failed = 0
        self.about = None
        self._lock = threading.Lock()       # the socket is used by the REP loop's thread and the temperatures' thread
        self._sock = (ctx or zmq.Context.instance()).socket(zmq.PUB)
        self._sock.setsockopt(zmq.SNDHWM, SNDHWM)
        self._sock.setsockopt(zmq.LINGER, 0)
        try:
            self._sock.bind(addr)
        except zmq.ZMQError:
            self._sock.close()
            raise

    def attach(self, server):
        self.about = model_about(server.agent)
        server.on_health = self.status
        self.status(server)
        return self

    def step(self, server):
        """The act just answered, if the last request was one (a refused act, hello, reset ...: nothing)."""
        act = server.last_act
        if act is not None:
            self._send(lambda: step_message(act, server.episode, time.time()))

    def status(self, server):
        self._send(lambda: status_message(server, self.about, time.time()))

    def _send(self, make):
        try:
            data = encode(make())
            with self._lock:
                if self._sock is not None:
                    self._sock.send(data, self._zmq.NOBLOCK)
        except Exception as ex:                 # the display's loss, never the driving's
            self.failed += 1
            if self.failed == 1:
                self.log(f"telemetry failed (said once): {type(ex).__name__}: {ex}")

    def close(self):
        with self._lock:
            if self._sock is not None:
                self._sock.close()
                self._sock = None
