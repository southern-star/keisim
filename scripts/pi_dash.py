#!/usr/bin/env python3
"""The Raspberry Pi's own display (docs/raspi.md): what scripts/pi_server.py --telemetry publishes, as a page for the
full-screen browser on the Pi.

  .venv-hailo/bin/python scripts/pi_dash.py                 then http://127.0.0.1:8090
  uv run scripts/pi_dash.py --demo                          a made-up drive: no Pi, no PC
  uv run scripts/pi_dash.py --demo wait                     one screen only: run, wait or down
  .venv-hailo/bin/python scripts/pi_dash.py --record drive.jsonl      keep the server's messages too, one a line
  uv run scripts/pi_dash.py --replay drive.jsonl            show them again as they came, over and over

A process of its own, so that nothing here can hold the inference up: it keeps only the latest messages, and shows a
waiting screen when the PC, or the server itself, is not there. GET / is the page (keipilot/dash/index.html), GET
/events Server-Sent Events:

  step     the latest step message with the wheel's and the tyres' angles (wheel_deg, clockwise positive as CSS has it;
           tyre_deg, left positive), at most --max_hz
  status   once a second, and as soon as the screen changes: {screen: run | wait | down, why, model, backend, safety,
           health, episode, rate: {hz, ms: {pre, head, tail, infer, post, total}} (the last RATE_S seconds: the steps'
           rate and the medians of their times), last: {episode, steps, act_ms}, buttons: --buttons}

With --buttons (deploy/pi/keidash.service has it) the page has a button that closes it and one that switches the Pi
off: POST /close and /poweroff, from this machine's own page only. The demo shows them and does nothing.

The standard library, numpy and pyzmq only (both of the Pi's environments have them).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from keipilot.telemetry import ADDR, WHEEL_RATIO, tyre_deg, wheel_css_deg  # noqa: E402

PAGE = os.path.join(ROOT, "keipilot", "dash", "index.html")
DOWN_S = 3.0            # nothing from the server for this long: it is not running
QUIET_S = 5.0           # an episode without an act for this long: the PC has gone (it ended without a bye)
RATE_S = 2.0            # the shown rate and times are over this long
MAX_GAP_S = 10.0        # a replay waits no longer than this (a server that was stopped, the Pi's clock set at its start)
THERMAL = "/sys/class/thermal/thermal_zone0/temp"


def own_temperature():
    """The Pi's temperature read here (the server's readings stop with it); None elsewhere."""
    try:
        with open(THERMAL) as f:
            return round(int(f.read()) / 1000, 1)
    except (OSError, ValueError):
        return None


class Hub:
    """The latest messages, and which screen they make. put() from the one receiving thread, the rest from any."""

    def __init__(self, ratio=WHEEL_RATIO, clock=time.monotonic):
        self.ratio, self.clock = ratio, clock
        self.cond = threading.Condition()
        self.step, self.n_step, self.t_step = None, 0, -math.inf
        self.status, self.t_status = None, -math.inf
        self.latest = None                              # the last message's type
        self.episode, self.seq, self.act_ms = None, -1, []      # the episode being driven, or the last one
        self.recent = collections.deque()               # (when it came, its ms) of the last RATE_S seconds' steps

    def put(self, m):
        if not isinstance(m, dict):
            return
        with self.cond:
            if m.get("type") == "step":
                total = float(m["ms"]["total"])
                if m["seq"] <= self.seq or m["episode"] != self.episode:
                    self.episode, self.act_ms = m["episode"], []
                    self.recent.clear()
                self.seq = m["seq"]
                self.act_ms.append(total)
                self.step = {**m, "wheel_deg": round(wheel_css_deg(m["steer"], self.ratio), 1),
                             "tyre_deg": round(tyre_deg(m["steer"]), 1)}
                self.n_step, self.t_step = self.n_step + 1, self.clock()
                self.recent.append((self.t_step, m["ms"]))
                while self.recent[0][0] < self.t_step - RATE_S:
                    self.recent.popleft()
            elif m.get("type") == "status":
                self.status, self.t_status = m, self.clock()
            else:
                return
            self.latest = m["type"]
            self.cond.notify_all()

    def screen(self):
        """(run | wait | down, why)."""
        now = self.clock()
        if now - max(self.t_step, self.t_status) > DOWN_S:
            return "down", "server"
        idle = self.latest == "status" and self.status["state"] == "idle"
        if not idle and now - self.t_step <= QUIET_S:
            return "run", None
        # reset but no act yet (the PC is making the town), or an episode whose acts have stopped (the PC has gone)
        return "wait", "idle" if idle else "ready" if self.status["episode"] != self.episode else "quiet"

    def rate(self):
        """The steps a second and the medians of their times over the last RATE_S seconds; None before two steps."""
        span = self.recent[-1][0] - self.recent[0][0] if self.recent else 0.0
        if span <= 0:
            return None
        ms = [x for _, x in self.recent]
        return {"hz": round((len(ms) - 1) / span, 1),
                "ms": {k: round(statistics.median(x[k] for x in ms), 1) for k in ms[-1] if all(k in x for x in ms)}}

    def view(self):
        """The status event."""
        with self.cond:
            screen, why = self.screen()
            s = self.status or {}
            last = {"episode": self.episode, "steps": len(self.act_ms),
                    "act_ms": round(statistics.median(self.act_ms), 1)} if self.act_ms and screen != "run" else None
            out = {"screen": screen, "why": why, "last": last}
            if screen == "down":
                return {**out, "health": {"temp_c": own_temperature()}}
            return {**out, **{k: s.get(k) for k in ("model", "backend", "safety", "health")}, "episode": self.episode,
                    "rate": self.rate() if screen == "run" else None}


class Recorder:
    """The messages as they came, one JSON a line. A file already there is never written over; when the disk refuses,
    the recording ends and the display goes on."""

    def __init__(self, path):
        self.f = open(path, "xb", buffering=0)          # a line is in the file at once: the power may go at any time

    def __call__(self, data):
        if self.f is None:
            return
        try:
            self.f.write(data + b"\n")
        except OSError as ex:
            print(f"the recording ends here: {ex}", flush=True)
            self.close()

    def close(self):
        f, self.f = self.f, None
        if f is not None:
            try:
                f.close()
            except OSError:
                pass


def receive(hub, addr, stop=lambda: False, record=None):
    """Every message of the server's PUB into the hub (the socket finds the server again by itself), and into record."""
    import zmq
    sock = zmq.Context.instance().socket(zmq.SUB)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.connect(addr)
    try:
        while not stop():
            if sock.poll(200):
                data = sock.recv()
                if record is not None:
                    record(data)
                try:
                    hub.put(json.loads(data))
                except (ValueError, KeyError, TypeError) as ex:      # another version's message
                    print(f"a message was left out: {type(ex).__name__}: {ex}", flush=True)
    finally:
        sock.close()


def recorded(path):
    """(t, message) of each line of a recording; a line cut off (the power went) or not a message is left out."""
    with open(path, "rb") as f:
        for line in f:
            try:
                m = json.loads(line)
                yield float(m["t"]), m
            except (ValueError, KeyError, TypeError):
                pass


def replay(hub, path, stop=lambda: False, sleep=time.sleep, clock=time.monotonic, times=math.inf):
    """A recording into the hub, spaced as its messages were (t), from the start again a second after its end."""
    k = 0
    while not stop() and k < times:
        t_last, due = None, clock()
        for t, m in recorded(path):
            due += 0.0 if t_last is None else min(max(t - t_last, 0.0), MAX_GAP_S)
            t_last = t
            while not stop() and (wait := due - clock()) > 0:
                sleep(min(wait, 0.2))
            if stop():
                return
            try:
                hub.put(m)
            except (ValueError, KeyError, TypeError) as ex:
                print(f"a message was left out: {type(ex).__name__}: {ex}", flush=True)
        k += 1
        sleep(1.0)


# ---------------------------------------------------------------------------------------------------- the demo
DEMO_DT = 0.1
#        until s, throttle, brake, the steer's peak over the stretch (positive: left), command (0 left, 1 on, 2 right)
DEMO = ((6, 0.70, 0, 0, 1), (10, 0.22, 0, 0.03, 1), (12, 0, 0.25, 0, 0), (18, 0.15, 0, 0.80, 0), (22, 0.60, 0, 0, 1),
        (23.5, 0, 0.25, 0, 2), (28.5, 0.15, 0, -0.62, 2), (32, 0.35, 0, -0.03, 1), (36, 0, 0.35, 0, 1),
        (42, 0, 0.30, 0, 1), (46, 0.75, 0, 0, 1))


def demo_steps():
    """One made-up drive: moving off, a left turn (BrakeHold before it), a right turn on the arrow (YieldHold before
    it), a stop at a red light held by RedHold, off again."""
    v, t0, seq, t = 0.0, 0.0, 0, 0.0
    for until, thr, brk, peak, cmd in DEMO:
        while t < until - 1e-6:
            f = (t - t0) / (until - t0)
            steer = peak * math.sin(math.pi * f) ** 2 + 0.004 * math.sin(3.1 * t)
            b = brk if v > 0.05 or brk == 0.30 else 0.0
            red = 32 <= t < 42
            stood = red and v < 0.3
            v = max(0.0, v + (3.2 * thr - 8 * b - 0.045 * v) * DEMO_DT)
            arrow, held_b, held_y = cmd == 2, 10 <= t < 12, 22 <= t < 23.5
            tl = ([0.97, 0.01, 0.01, 0.01, 0.0] if red else [0.06, 0.01, 0.01, 0.01, 0.91] if arrow else
                  [0.01, 0.01, 0.02, 0.96, 0.0] if 12 <= t < 22 else [0.01, 0.01, 0.96, 0.02, 0.0])
            raw = 1.4 if stood else 0.0 if red else 4.5 if cmd != 1 else 9.0
            target = 0.0 if stood or held_y else 2.5 if held_b else raw
            pre, head, tail = 1.0, 5.1 + 0.2 * math.sin(t), 9.5 + 0.6 * math.sin(1.7 * t)
            yield {"v": 1, "type": "step", "t": time.time(), "episode": "demo", "seq": seq, "t_sim": round(t, 1),
                   "dt": DEMO_DT, "speed": v, "command": cmd, "target_point": [18.0, 12 * steer], "steer": steer,
                   "throttle": thr, "brake": b, "target_speed": target, "target_speed_raw": raw,
                   "held": {"brake": held_b, "red": stood, "yield": held_y}, "tl": tl.index(max(tl)), "tl_probs": tl,
                   "stand_m": 0.0 if v < 0.1 else 10.0, "yield_tta": 9.0,
                   "path": [[2.0 * k, steer * (2.0 * k) ** 2 / 22] for k in range(1, 11)],
                   "ms": {"pre": pre, "head": head, "tail": tail, "infer": head + tail, "post": 0.3,
                          "total": pre + head + tail + 0.3}}
            seq, t = seq + 1, t + DEMO_DT
        t0 = until


def demo_status(state, t):
    return {"v": 1, "type": "status", "t": time.time(), "state": state, "episode": None if state == "idle" else "demo",
            "model": "keipilot_mc_drive", "backend": "hailo", "n_cams": 2, "code": "demo",
            "safety": {"brake_hold": True, "red_hold": True, "start_hold": True, "yield_hold": [4, 1, 3.5]},
            "health": {"temp_c": round(47 + 2 * math.sin(t / 9), 1), "throttled": "0x0", "arm_mhz": 2400,
                       "hailo_c": round(33.5 + math.sin(t / 7), 1)}}


def demo(hub, what, stop=lambda: False, sleep=time.sleep):
    """The made-up drive (run), the waiting screen after one (wait), the server gone after one (down), or each in turn
    (all), for ever."""
    if what in ("wait", "down"):                        # there was a drive before
        for m in demo_steps():
            hub.put(m)
    k = 0
    while not stop():
        if what in ("run", "all"):
            for m in demo_steps():
                if stop():
                    return
                if k % 10 == 0:
                    hub.put(demo_status("episode", k * DEMO_DT))
                hub.put(m)
                k += 1
                sleep(DEMO_DT)
        if what in ("wait", "all"):
            for _ in range(8):
                hub.put(demo_status("idle", k * DEMO_DT))
                k += 10
                sleep(1.0)
        if what in ("down", "all"):
            sleep(8.0)


# ---------------------------------------------------------------------------------------------------- the buttons
# close: stopped, not failed, so systemd does not open it again; --no-block: the page gets its answer before it goes
ACTIONS = {"close": ("systemctl", "--user", "--no-block", "stop", "keidash-kiosk.service"),
           "poweroff": ("systemctl", "--no-ask-password", "poweroff")}


def act(name):
    """What a button does; None, or why it could not."""
    try:
        r = subprocess.run(ACTIONS[name], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as ex:
        return str(ex)
    return None if r.returncode == 0 else r.stderr.strip() or f"exit code {r.returncode}"


def act_demo(name):
    print(f"{name}: the demo does nothing", flush=True)


# ---------------------------------------------------------------------------------------------------- the pages
class Handler(BaseHTTPRequestHandler):
    hub, min_gap, act = None, 0.05, None

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            with open(PAGE, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.events()
            except OSError:                             # the browser closed the page
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        name = self.path[1:]
        if self.act is None or name not in ACTIONS:
            return self.send_error(404)
        # only this machine's own page: another site's page cannot add the header, nor come under this host's name
        if (self.client_address[0] != "127.0.0.1" or self.headers.get("X-KeiDash") != "1"
                or self.headers.get("Host", "").rsplit(":", 1)[0] not in ("127.0.0.1", "localhost")):
            return self.send_error(403)
        why = self.act(name)
        if why:
            print(f"{name}: {why}", flush=True)
        body = json.dumps({"error": why}).encode()
        self.send_response(500 if why else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:                                 # the page has gone already
            pass

    def events(self):
        hub, sent, shown, t_status, t_step = self.hub, None, None, -math.inf, -math.inf
        self.wfile.write(b"retry: 1000\n\n")
        while True:
            now = time.monotonic()
            with hub.cond:
                screen = hub.screen()
                step, n = hub.step, hub.n_step
            if screen != shown or now - t_status >= 1.0:            # before the step: the page knows its screen
                self.event("status", {**hub.view(), "buttons": self.act is not None})
                shown, t_status = screen, now
            if screen[0] == "run" and n != sent and now - t_step >= self.min_gap:
                self.event("step", step)
                sent, t_step = n, now
            held_back = screen[0] == "run" and n != sent
            with hub.cond:
                if hub.n_step == n and not held_back:
                    hub.cond.wait(0.2)                  # the next message (the second's status and a timeout: look too)
            if held_back:
                time.sleep(max(0.001, self.min_gap - (time.monotonic() - t_step)))

    def event(self, kind, data):
        self.wfile.write(f"event: {kind}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode())
        self.wfile.flush()

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"               # on Windows it would let two servers share the port


def make_server(hub, bind, max_hz=20.0, act=None):
    """act(name): what the page's buttons do (None: it has none)."""
    host, port = bind.rsplit(":", 1)
    return Server((host, int(port)), type("DashHandler", (Handler,), {
        "hub": hub, "min_gap": 1.0 / max_hz, "act": None if act is None else staticmethod(act)}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sub", default=ADDR, help="pi_server.py --telemetry's address")
    ap.add_argument("--bind", default="127.0.0.1:8090",
                    help="the page's address (8080 is ai-hat-drive's; 0.0.0.0:8090 shows it to the LAN too, unguarded)")
    ap.add_argument("--steer_ratio", type=float, default=WHEEL_RATIO,
                    help="the drawn wheel's turn for the tyres' (default: 450 deg at full steer, as KeiView's)")
    ap.add_argument("--max_hz", type=float, default=20.0, help="the page gets at most this many steps a second")
    ap.add_argument("--demo", nargs="?", const="all", choices=("all", "run", "wait", "down"),
                    help="a made-up drive instead of the server's messages (or one screen only)")
    ap.add_argument("--record", metavar="FILE", help="keep the server's messages in this new file (JSON lines)")
    ap.add_argument("--replay", metavar="FILE", help="show a --record file instead of the server's messages")
    ap.add_argument("--buttons", action="store_true",
                    help="the page can close itself (keidash-kiosk) and switch this machine off")
    args = ap.parse_args()
    if sum(x is not None for x in (args.demo, args.record, args.replay)) > 1:
        ap.error("--demo, --record and --replay: one of them at a time")
    hub, record = Hub(args.steer_ratio), None
    if args.record:
        try:
            record = Recorder(args.record)
        except OSError as ex:                           # already there, or no such folder
            ap.error(f"--record: {ex}")
    if args.replay:
        try:
            if next(recorded(args.replay), None) is None:
                ap.error(f"--replay: no messages in {args.replay}")
        except OSError as ex:
            ap.error(f"--replay: {ex}")
    source, a = ((demo, (hub, args.demo)) if args.demo else (replay, (hub, args.replay)) if args.replay else
                 (receive, (hub, args.sub, lambda: False, record)))
    threading.Thread(target=source, args=a, daemon=True).start()
    httpd = make_server(hub, args.bind, args.max_hz, act_demo if args.demo else act if args.buttons else None)
    print(f"http://{args.bind}/  from {'the demo' if args.demo else args.replay or args.sub}"
          + (f", kept in {args.record}" if record else ""), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
