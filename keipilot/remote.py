"""KeiPilot over the LAN (docs/raspi.md): the Raspberry Pi runs the whole of act(), the PC sends each observation.

Protocol v1 (KeiPilot_RasPi_Handoff.md 5): ZeroMQ REQ (the PC) / REP (the Pi), TCP, port 5555. A message is multipart:
frame 0 a UTF-8 JSON header, the frames after it binary (camera images, the seg).

  hello      -> the model and the machine (OnnxAgent.info, the protocol version, the code's hash, the host)
  configure  {brake_hold, red_hold, start_hold, yield_hold: null | true | [numbers]} -> what was set
  reset      {episode: "town:episode"} -> {ok}; the follower, the safety layers and stand_m start again
  act        {seq, t_sim, dt, command, target_point, speed, route_pts, goal_d, imgs: [{h, w, enc, order}], with_seg}
             + K raw BGR uint8 images (the rig's order)
             -> {seq, action, path, target_speed, target_speed_raw, tl, tl_probs, speed_probs, [yield_tta], stand_m,
                 ms: {pre, infer, post, total}, [health]} (+ the first camera's seg, uint8 40x80, if with_seg)
             health (at most once a second): {temp_c, throttled, arm_mhz} (+ hailo_c on the Hailo-8L)
  bye        -> {ok}

Every reply carries ok; a refused request gets {ok: false, error} and the server goes on (a skipped seq, act before
reset, the wrong images). Numbers travel as JSON numbers: a float32 widened to a Python float comes back exactly.

The Pi side: AgentServer (the requests on an OnnxAgent; the images from an ImageSource, LanImageSource being the
message's own frames, so that a V4L2 capture can come in later without touching the server) and serve() (the REP loop,
scripts/pi_server.py). The PC side: RemoteAgent (KeiPilotAgent's act / reset / model over the link) and ShadowAgent
(--shadow: the same ONNX file on the PC every step, compared with the Pi's answer; the Pi's action drives).
numpy only at import (zmq and onnxruntime when used).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import threading
import time
from types import SimpleNamespace

import numpy as np

PROTO = 1
PORT = 5555
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the files whose code decides an act() on the Pi: hello gives their hash, so that a PC can tell its copy is the same
CODE_FILES = ("keipilot/onnx_agent.py", "keipilot/safety.py", "keipilot/remote.py", "keisim/control.py",
              "keisim/expert.py", "keipilot/hailo_agent.py")


class RemoteError(RuntimeError):
    """The link failed (no answer in time) or the Pi refused a request."""


# ---------------------------------------------------------------------------------------------------- shared
def vcgencmd(*args):
    """vcgencmd's answer (the Pi), else None."""
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def health():
    """Temperature (deg C), get_throttled and the ARM clock (MHz) on a Pi; Nones elsewhere."""
    t, th, clk = vcgencmd("measure_temp"), vcgencmd("get_throttled"), vcgencmd("measure_clock", "arm")
    return {"temp_c": float(t.split("=")[1].split("'")[0]) if t else None,
            "throttled": th.split("=")[1] if th else None,
            "arm_mhz": round(int(clk.split("=")[1]) / 1e6) if clk else None}


def code_sha256():
    """A hash over CODE_FILES (the first 12 hex digits; None if one is missing)."""
    h = hashlib.sha256()
    for rel in CODE_FILES:
        try:
            with open(os.path.join(ROOT, rel), "rb") as f:
                h.update(f.read().replace(b"\r\n", b"\n"))      # a Windows checkout and the Pi's copy hash alike
        except OSError:
            return None
    return h.hexdigest()[:12]


def git_commit():
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def jsonable(x):
    """numpy values -> JSON's: arrays to lists, numpy scalars to Python numbers, inf / nan to None."""
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def pack(head, frames=()):
    return [json.dumps(jsonable(head), separators=(",", ":")).encode()] + list(frames)


def encode_imgs(bgr):
    """An observation's image (H,W,3 BGR uint8) or a rig's list of them -> (the header's imgs, the frames)."""
    imgs = list(bgr) if isinstance(bgr, (list, tuple)) else [bgr]
    desc, frames = [], []
    for im in imgs:
        im = np.ascontiguousarray(im, dtype=np.uint8)
        if im.ndim != 3 or im.shape[2] != 3:
            raise ValueError(f"an image is H x W x 3 BGR uint8 (got {im.shape})")
        desc.append({"h": int(im.shape[0]), "w": int(im.shape[1]), "enc": "raw", "order": "bgr"})
        frames.append(im.data)
    return desc, frames


def decode_imgs(desc, frames):
    """The header's imgs and the frames after it -> the images (H,W,3 BGR uint8, views on the frames)."""
    if not isinstance(desc, list) or len(desc) != len(frames):
        raise ValueError(f"imgs describes {len(desc) if isinstance(desc, list) else desc!r} image(s), "
                         f"{len(frames)} frame(s) came")
    out = []
    for d, fr in zip(desc, frames):
        if d.get("enc", "raw") != "raw" or d.get("order", "bgr") != "bgr":
            raise ValueError(f"only raw BGR images (got enc={d.get('enc')!r} order={d.get('order')!r})")
        h, w = int(d["h"]), int(d["w"])
        buf = memoryview(fr)
        if buf.nbytes != h * w * 3:
            raise ValueError(f"an image of {h}x{w}x3 is {h * w * 3} bytes (got {buf.nbytes})")
        out.append(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
    return out


# ---------------------------------------------------------------------------------------------------- the Pi
class ImageSource:
    """Where the Pi's camera images come from: get(head, frames) -> the images in the rig's order."""

    def get(self, head, frames):
        raise NotImplementedError


class LanImageSource(ImageSource):
    """The images the act message carries (protocol v1)."""

    def get(self, head, frames):
        return decode_imgs(head.get("imgs"), frames)


class AgentServer:
    """The requests of protocol v1 on an OnnxAgent (one PC and one episode at a time: the safety layers keep state).
    handle(frames) -> the reply's frames; it never raises."""

    HEALTH_EVERY = 1.0          # s: act replies carry the temperature and get_throttled at most this often

    def __init__(self, agent, source=None, log=None):
        self.agent = agent
        self.source = source or LanImageSource()
        self.log = log or (lambda *a: None)
        self.episode = None
        self.seq = None                  # the seq the next act must have
        self.steps = []                  # this episode's ms.total
        # for a display on the Pi (keipilot/telemetry.py): the act the last request was (None: another or a refused
        # request), and a function called with the server after each reading of the temperatures
        self.last_act, self.on_health = None, None
        self._health_t = -1e9
        # vcgencmd takes ~3 ms a call (a process each): a thread reads it every second, act only copies the latest
        self._health = self._read_health()
        threading.Thread(target=self._watch_health, daemon=True).start()

    def _read_health(self):
        """health(), and the agent's own if it has one (HailoAgent: the Hailo's temperature, hailo_c)."""
        h = health()
        extra = getattr(self.agent, "health", None)
        if callable(extra):
            try:
                h.update(extra())
            except Exception:           # a reading that fails is left out, the server keeps going
                pass
        return h

    def _watch_health(self):
        while True:
            time.sleep(self.HEALTH_EVERY)
            self._health = self._read_health()
            if self.on_health is not None:
                self.on_health(self)

    @property
    def latest_health(self):
        return self._health

    def handle(self, frames):
        t_recv = time.perf_counter()
        extra = []
        self.last_act = None
        try:
            try:
                head = json.loads(bytes(frames[0]))
            except (ValueError, UnicodeDecodeError) as ex:
                raise ValueError(f"the header is not JSON ({ex})") from None
            if not isinstance(head, dict):
                raise ValueError("the header is not a JSON object")
            if head.get("v", PROTO) != PROTO:
                raise ValueError(f"protocol v{head.get('v')} (this server speaks v{PROTO})")
            op = head.get("op")
            fn = getattr(self, f"op_{op}", None) if isinstance(op, str) else None
            if fn is None:
                raise ValueError(f"unknown op {op!r}")
            reply, extra = fn(head, frames[1:])
            reply = {"ok": True, **reply}
        except Exception as ex:                  # a refused request: say why, keep serving
            reply = {"ok": False, "error": f"{type(ex).__name__}: {ex}"}
            self.log(f"refused: {reply['error']}")
        if "ms" in reply:
            reply["ms"]["total"] = (time.perf_counter() - t_recv) * 1e3
        return pack(reply, extra)

    # ---- the requests
    def op_hello(self, head, frames):
        return {"v": PROTO, **self.agent.info(), "safety": self.agent.safety, "code": code_sha256(),
                "commit": git_commit(), "host": platform.node()}, []

    def op_configure(self, head, frames):
        yh = head.get("yield_hold")
        if yh is not None and not isinstance(yh, (bool, list)):
            raise ValueError(f"yield_hold is null, true or a list of numbers (got {yh!r})")
        self.agent.set_safety(brake_hold=bool(head.get("brake_hold", False)), red_hold=bool(head.get("red_hold", False)),
                              yield_hold=yh, start_hold=bool(head.get("start_hold", False)))
        self.episode, self.seq = None, None          # new layers: a reset before the next act
        self.log(f"configure {self.agent.safety}")
        return dict(self.agent.safety), []

    def op_reset(self, head, frames):
        self._end_episode()
        self.agent.reset()
        self.episode, self.seq, self.steps = str(head.get("episode", "")), 0, []
        return {}, []

    def op_act(self, head, frames):
        if self.seq is None:
            raise ValueError("act before reset (or after configure / bye)")
        seq = head.get("seq")
        if seq != self.seq:
            raise ValueError(f"seq {seq!r}, expected {self.seq} (a step was skipped or sent twice)")
        imgs = self.source.get(head, frames)
        n, hw = self.agent.model.n_cams, tuple(self.agent.model.image_hw)
        if len(imgs) != n:
            raise ValueError(f"the model takes {n} camera image(s) (got {len(imgs)})")
        for im in imgs:
            if im.shape[:2] != hw:
                raise ValueError(f"the model takes {hw[0]}x{hw[1]} images (got {im.shape[0]}x{im.shape[1]})")
        tp = head.get("target_point")
        if not (isinstance(tp, list) and len(tp) == 2):
            raise ValueError(f"target_point is [x, y] (got {tp!r})")
        route = head.get("route_pts")
        goal_d = head.get("goal_d")
        with_seg = bool(head.get("with_seg", False))
        ms = {}
        action, p = self.agent.act(imgs[0] if n == 1 else imgs, int(head["command"]), np.asarray(tp, np.float32),
                                   float(head["speed"]), float(head["dt"]), with_seg=with_seg,
                                   route=None if route is None else np.asarray(route, np.float32),
                                   goal_d=None if goal_d is None else float(goal_d), ms=ms)
        self.seq += 1
        reply = {"seq": seq, "action": action, "path": p["path"], "target_speed": p["target_speed"],
                 "target_speed_raw": p.get("target_speed_raw", p["target_speed"]), "tl": p["tl"],
                 "tl_probs": p["tl_probs"], "speed_probs": p["speed_probs"], "stand_m": self.agent.stand_m, "ms": ms}
        if "yield_tta" in p:
            reply["yield_tta"] = p["yield_tta"]
        now = time.monotonic()
        if now - self._health_t >= self.HEALTH_EVERY:
            reply["health"], self._health_t = self._health, now
        extra = []
        if with_seg:
            seg = np.ascontiguousarray(p["seg"], np.uint8)
            reply["seg"] = {"h": int(seg.shape[0]), "w": int(seg.shape[1])}
            extra = [seg.data]
        self.steps.append(ms)
        self.last_act = {"head": head, "action": action, "p": p, "stand_m": self.agent.stand_m, "ms": ms}
        return reply, extra

    def op_bye(self, head, frames):
        self._end_episode()
        self.episode, self.seq = None, None
        return {}, []

    def _end_episode(self):
        if self.steps:
            tot = np.array([s.get("total", s["pre"] + s["infer"] + s["post"]) for s in self.steps])
            self.log(f"episode {self.episode}: {len(tot)} steps, act {np.median(tot):.1f} ms median, "
                     f"{np.percentile(tot, 95):.1f} p95, {self._health}")
        self.steps = []


def serve(server, bind, stop=None, poll_ms=200, ctx=None, after_reply=None):
    """The REP loop: server.handle on every request until stop() (or Ctrl-C). ctx: a zmq.Context (tests: inproc).
    after_reply(server): called once each reply has been sent, so its time is in neither ms.total nor the PC's rtt
    (telemetry.Publisher.step; it must not raise)."""
    import zmq
    ctx = ctx or zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(bind)
    try:
        while not (stop and stop()):
            if not sock.poll(poll_ms):
                continue
            frames = sock.recv_multipart(copy=False)
            reply = server.handle([f.buffer for f in frames])
            # handle() timed ms.total up to here; the send itself is the link's
            sock.send_multipart(reply, copy=False)
            if after_reply is not None:
                after_reply(server)
    finally:
        sock.close()


# ---------------------------------------------------------------------------------------------------- the PC
def hello(addr, timeout=5.0):
    """The Pi's hello alone (a check before the run: its model, camera count and file hash)."""
    r = RemoteAgent(addr, timeout=timeout, configure=None)
    try:
        return r.info
    finally:
        r.close(bye=False)


class RemoteAgent:
    """KeiPilotAgent's act() / reset() / model, run by scripts/pi_server.py across the LAN (lockstep: act waits for
    the answer). The safety layers are the Pi's, set by configure from these arguments.

    last: the latest step's times (ms): prep (the message), rtt (send to the reply), pi (the Pi's ms), net (rtt less
    the Pi's total); timings: this episode's; health: the Pi's latest temperature and get_throttled."""

    def __init__(self, addr, brake_hold=False, red_hold=False, yield_hold=None, start_hold=False, timeout=5.0,
                 configure=True):
        import zmq
        self._zmq = zmq
        self.addr, self.timeout = addr, float(timeout)
        self._ctx = zmq.Context.instance()
        self._sock = None
        self._connect()
        self.info, _, _ = self._call({"op": "hello"})
        if self.info.get("v") != PROTO:
            raise RemoteError(f"{addr} speaks protocol v{self.info.get('v')} (this PC v{PROTO})")
        inputs = self.info["inputs"]
        shape = inputs.get("imgs", inputs.get("img"))
        self.model = SimpleNamespace(n_cams=int(self.info["n_cams"]), image_hw=(int(shape[-2]), int(shape[-1])),
                                     speed_input="speed" in inputs, mem_input="stand" in inputs,
                                     route_input="route" in inputs, aux_yield="yield_tta" in self.info["outputs"],
                                     history=False)
        self.safety = None
        if configure:
            yh = None if not yield_hold else True if yield_hold is True else list(yield_hold)
            self.safety, _, _ = self._call({"op": "configure", "brake_hold": bool(brake_hold),
                                            "red_hold": bool(red_hold), "start_hold": bool(start_hold),
                                            "yield_hold": yh})
            self.safety.pop("ok", None)
        self.episode = None
        self.seq, self.t_sim, self.stand_m = 0, 0.0, None
        self.last, self.timings, self.health = None, [], None

    def _connect(self):
        if self._sock is not None:
            self._sock.close(linger=0)
        self._sock = self._ctx.socket(self._zmq.REQ)
        self._sock.setsockopt(self._zmq.LINGER, 0)
        self._sock.connect(self.addr)

    def _call(self, head, frames=()):
        """Send one request, wait for its reply (timeout: the socket is made again and RemoteError raised)."""
        return self._recv(head, self._send(head, frames))

    def _send(self, head, frames=()):
        t0 = time.perf_counter()
        self._sock.send_multipart(pack({"v": PROTO, **head}, frames), copy=False)
        return t0

    def _recv(self, head, t0):
        if not self._sock.poll(max(0.0, self.timeout - (time.perf_counter() - t0)) * 1000):
            self._connect()              # a REQ socket that missed its reply cannot send again
            what = head["op"] + (f" seq {head['seq']}" if "seq" in head else "")
            raise RemoteError(f"no answer from {self.addr} in {self.timeout:g} s to {what}: is scripts/pi_server.py "
                              f"running there, and the link up? (the socket was made again)")
        reply = self._sock.recv_multipart()
        rtt = time.perf_counter() - t0
        r = json.loads(reply[0])
        if not r.get("ok", False):
            raise RemoteError(f"{self.addr} refused {head['op']}: {r.get('error')}")
        return r, reply[1:], rtt

    def reset(self, episode=None):
        self._call({"op": "reset", "episode": episode})
        self.episode = episode
        self.seq, self.t_sim, self.stand_m = 0, 0.0, None
        self.last, self.timings = None, []

    def act(self, rgb_bgr, command, target_point, speed, dt, with_seg=False, route=None, goal_d=None):
        return self.act_end(self.act_begin(rgb_bgr, command, target_point, speed, dt, with_seg, route, goal_d))

    def act_begin(self, rgb_bgr, command, target_point, speed, dt, with_seg=False, route=None, goal_d=None):
        """act() in two halves: send the observation (the PC may work while the Pi runs it), then act_end(the token)
        waits for the answer. Still lockstep: one act at a time."""
        t0 = time.perf_counter()
        desc, frames = encode_imgs(rgb_bgr)
        gd = None if goal_d is None or not math.isfinite(float(goal_d)) else float(goal_d)
        head = {"op": "act", "seq": self.seq, "t_sim": self.t_sim, "dt": float(dt), "command": int(command),
                "target_point": [float(v) for v in np.asarray(target_point, float).reshape(2)],
                "speed": float(speed), "route_pts": None if route is None else np.asarray(route, float),
                "goal_d": gd, "imgs": desc, "with_seg": bool(with_seg)}
        prep = time.perf_counter() - t0
        return head, prep, self._send(head, frames)

    def act_end(self, token):
        head, prep, t_send = token
        dt, with_seg = head["dt"], head["with_seg"]
        r, extra, rtt = self._recv(head, t_send)
        if r.get("seq") != self.seq:
            raise RemoteError(f"the reply is for seq {r.get('seq')}, not {self.seq}")
        p = {"path": np.asarray(r["path"], np.float32), "target_speed": float(r["target_speed"]),
             "target_speed_raw": float(r["target_speed_raw"]), "speed_probs": np.asarray(r["speed_probs"], np.float32),
             "tl": int(r["tl"]), "tl_probs": np.asarray(r["tl_probs"], np.float32), "stand_m": float(r["stand_m"])}
        if "yield_tta" in r:
            p["yield_tta"] = float(r["yield_tta"])
        if with_seg:
            s = r["seg"]
            p["seg"] = np.frombuffer(extra[0], np.uint8).reshape(s["h"], s["w"])
        if "health" in r:
            self.health = r["health"]
        self.seq += 1
        self.t_sim += float(dt)
        self.stand_m = p["stand_m"]
        self.last = {"prep": prep * 1e3, "rtt": rtt * 1e3, "pi": r["ms"], "net": rtt * 1e3 - r["ms"]["total"]}
        self.timings.append(self.last)
        return np.asarray(r["action"], float), p

    def timing_summary(self):
        """This episode's step times (ms): median, p95 and max of prep, rtt, net and the Pi's parts."""
        if not self.timings:
            return None
        cols = {"prep": [t["prep"] for t in self.timings], "rtt": [t["rtt"] for t in self.timings],
                "net": [t["net"] for t in self.timings]}
        for k in ("pre", "infer", "post", "total"):
            cols[f"pi_{k}"] = [t["pi"][k] for t in self.timings]
        for k in ("head", "tail"):                  # scripts/pi_server.py --hailo: the infer's two parts
            if all(k in t["pi"] for t in self.timings):
                cols[f"pi_{k}"] = [t["pi"][k] for t in self.timings]
        out = {k: {"median": round(float(np.median(v)), 2), "p95": round(float(np.percentile(v, 95)), 2),
                   "max": round(float(np.max(v)), 2)} for k, v in cols.items()}
        out["steps"] = len(self.timings)
        out["health"] = self.health
        return out

    def close(self, bye=True):
        if self._sock is None:
            return
        if bye:
            try:
                self._call({"op": "bye"})
            except RemoteError:
                pass
        self._sock.close(linger=0)
        self._sock = None


class ShadowAgent:
    """--shadow: the remote agent drives; the same ONNX file (its sha256 checked against the Pi's hello) runs on the
    PC with the same safety layers and inputs every step, and the two are compared: path and target_speed_raw (no
    state: the pass mark), target_speed and the action (for reference: the safety layers keep state and decode_speed
    switches at p[0] > 0.5, so a step on an edge can leave a lasting difference).

    A Pi on the Hailo (scripts/pi_server.py --hailo, hello's backend "hailo"): the file is the ONNX its head and tail
    were cut from (hello's source_sha256), the Pi's answers are the quantized model's, so the marks are the H3 gate's
    (docs/raspi_hailo_design.md 4.7): what the comparison is for is the distributions (summary: median, p95, max of the
    path's largest point distance and of target_speed_raw, the light's agreement), not the share within."""

    PATH_TOL = 0.01         # m
    RAW_TOL = 0.05          # m/s
    HAILO_TOL = (0.3, 0.5)  # m, m/s: the H3 gate's path p95 and target speed p95

    def __init__(self, remote, onnx_path, threads=None, path_tol=None, raw_tol=None):
        from .onnx_agent import OnnxAgent, file_sha256
        sha = file_sha256(onnx_path)
        hailo = remote.info.get("backend") == "hailo"
        key = "source_sha256" if "source_sha256" in remote.info else "sha256"
        if sha != remote.info[key]:
            raise ValueError(f"--shadow: {onnx_path} is not the Pi's model ({remote.info['model']}, {key} "
                             f"{str(remote.info[key])[:12]}..., this file {sha[:12]}...)")
        self.path_tol = path_tol if path_tol is not None else self.HAILO_TOL[0] if hailo else self.PATH_TOL
        self.raw_tol = raw_tol if raw_tol is not None else self.HAILO_TOL[1] if hailo else self.RAW_TOL
        s = remote.safety or {}
        self.remote = remote
        self.local = OnnxAgent(onnx_path, threads=threads, brake_hold=s.get("brake_hold", False),
                               red_hold=s.get("red_hold", False), start_hold=s.get("start_hold", False),
                               yield_hold=s.get("yield_hold"))
        self.model = remote.model
        self.rows = []

    def __getattr__(self, name):            # last, timings, health, info, stand_m, timing_summary, close ...
        if name == "remote":                # not set yet (no recursion)
            raise AttributeError(name)
        return getattr(self.remote, name)

    def reset(self, episode=None):
        self.remote.reset(episode)
        self.local.reset()
        self.rows = []

    def act(self, rgb_bgr, command, target_point, speed, dt, with_seg=False, route=None, goal_d=None):
        # the PC's run while the Pi works on the same observation. The rtt is read when the PC is done, so it holds
        # the PC's run if that was the slower (then rtt and net are upper bounds; measure the link without --shadow)
        token = self.remote.act_begin(rgb_bgr, command, target_point, speed, dt, with_seg, route, goal_d)
        la, lp = self.local.act(rgb_bgr, command, target_point, speed, dt, route=route, goal_d=goal_d)
        action, p = self.remote.act_end(token)
        self.rows.append((self.remote.seq - 1, float(np.abs(p["path"] - lp["path"]).max()),
                          abs(p["target_speed_raw"] - lp.get("target_speed_raw", lp["target_speed"])),
                          abs(p["target_speed"] - lp["target_speed"]), float(np.abs(action - la).max()),
                          abs(p["stand_m"] - self.local.stand_m),
                          float(np.linalg.norm(p["path"] - lp["path"], axis=-1).max()), float(p["tl"] == lp["tl"])))
        return action, p

    def summary(self, max_list=50):
        """This episode's comparison: the steps, the share within both marks, the largest differences, the steps
        outside (up to max_list: seq, path m, target_speed_raw m/s)."""
        if not self.rows:
            return None
        a = np.array(self.rows)
        ok = (a[:, 1] <= self.path_tol) & (a[:, 2] <= self.raw_tol)
        bad = [[int(r[0]), round(float(r[1]), 5), round(float(r[2]), 4)] for r in a[~ok][:max_list]]

        def dist(v):
            return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}

        return {"steps": len(a), "within": int(ok.sum()), "within_ratio": round(float(ok.mean()), 5),
                "path_max": float(a[:, 1].max()), "raw_max": float(a[:, 2].max()),
                "target_speed_max": float(a[:, 3].max()), "action_max": float(a[:, 4].max()),
                "stand_m_max": float(a[:, 5].max()), "tol": [self.path_tol, self.raw_tol],
                "path_dist": dist(a[:, 6]), "raw": dist(a[:, 2]), "target_speed": dist(a[:, 3]),
                "tl_agree": int(a[:, 7].sum()), "outside": bad}
