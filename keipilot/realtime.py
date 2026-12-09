"""--realtime (docs/raspi.md M5): the control loop on the wall clock, the driving agent on a thread of its own.

The simulator ticks every dt of wall time. At tick k the observation of state k is handed to RealtimeLink.submit
(the camera's shot: released at its own tick, though the PC drew it during the tick before) and the car gets the
newest action that has come back by then: the one before it again if none is new (a hold), full brake until the first.
The link's thread always takes the newest observation: one that waited while the agent was busy is replaced (dropped).
Its act() gets dt = the simulated time since the observation it last sent, so the agent's controller, stand_m and
safety layers keep the simulator's time. The agent (RemoteAgent: the Pi, unchanged) needs no change.

Per episode: latency_steps (tick applied - tick of the observation, for each answer the first time it is applied),
latency_ms (the same on the wall clock), held ticks, braked ticks (before the first answer), dropped observations,
and the ticks the PC itself overran (render_miss).
"""
from __future__ import annotations

import threading
import time

import numpy as np

BRAKE = np.array([0.0, 0.0, 1.0])


class RealtimeLink:
    def __init__(self, agent, dt, with_seg=False):
        self.agent, self.dt, self.with_seg = agent, float(dt), bool(with_seg)
        self._cv = threading.Condition()
        self._pending = None            # the newest observation not yet taken: (k, t_wall, args)
        self._result = None             # the newest answer: (action, p, k, t_wall of its observation, t_done)
        self._stop = False
        self._error = None
        self._last_k = None
        self.submitted = self.sent = self.dropped = 0
        self.act_ms = []                # wall time of each act() on the thread
        self.thread = threading.Thread(target=self._run, name="realtime-link", daemon=True)
        self.thread.start()

    def submit(self, k, imgs, command, target_point, speed, route=None, goal_d=None):
        """The observation of tick k (copied: the simulator may draw the next one into the same arrays)."""
        self._raise()
        imgs = [np.array(im, copy=True) for im in imgs] if isinstance(imgs, (list, tuple)) \
            else np.array(imgs, copy=True)
        job = (k, time.perf_counter(), (imgs, int(command), np.array(target_point, copy=True), float(speed),
                                        None if route is None else np.array(route, copy=True), goal_d))
        with self._cv:
            if self._pending is not None:
                self.dropped += 1
            self._pending = job
            self.submitted += 1
            self._cv.notify()

    def latest(self):
        """The newest answer (action, p, k of its observation, t_wall of that observation, t_done), or None."""
        self._raise()
        with self._cv:
            return self._result

    def close(self, timeout=30.0):
        """Stop after the act() in flight (the agent is then free for reset)."""
        with self._cv:
            self._stop = True
            self._cv.notify()
        self.thread.join(timeout)
        if self.thread.is_alive():
            raise RuntimeError("the realtime link's act() did not end")

    def _raise(self):
        if self._error is not None:
            raise self._error

    def _run(self):
        while True:
            with self._cv:
                while self._pending is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                k, t_obs, (imgs, command, tp, speed, route, goal_d) = self._pending
                self._pending = None
            # the simulated time since the observation sent before (dropped ones are skipped over)
            dt = self.dt if self._last_k is None else (k - self._last_k) * self.dt
            self._last_k = k
            t0 = time.perf_counter()
            try:
                action, p = self.agent.act(imgs, command, tp, speed, dt, with_seg=self.with_seg, route=route,
                                           goal_d=goal_d)
            except Exception as ex:          # the main loop raises it at its next submit / latest
                self._error = ex
                return
            t1 = time.perf_counter()
            with self._cv:
                self._result = (np.asarray(action, float), p, k, t_obs, t1)
                self.sent += 1
                self.act_ms.append((t1 - t0) * 1e3)


class RealtimeClock:
    """The ticks of the control loop on the wall clock, and what the main loop records per episode."""

    def __init__(self, link, period):
        self.link, self.period = link, float(period)
        self.t_tick = time.perf_counter()
        self.applied_k = None
        self.lat_steps, self.lat_ms, self.over_ms, self.step_ms = [], [], [], []
        self.held = self.braked = self.misses = self.ticks = 0
        self.late = None                # ticks between the applied action's observation and this tick (None: braking)
        self.fresh = False              # this tick's action is a new one (not held)
        self._t_start = self.t_tick

    def action(self, k):
        """At tick k (after submit): the action for the car and the plan it came with (None before the first)."""
        self.ticks += 1
        res = self.link.latest()
        if res is None:
            self.braked += 1
            self.late, self.fresh = None, False
            return BRAKE, None
        action, p, k_obs, t_obs, _ = res
        self.late, self.fresh = k - k_obs, k_obs != self.applied_k
        if self.fresh:
            self.lat_steps.append(k - k_obs)
            self.lat_ms.append((time.perf_counter() - t_obs) * 1e3)
            self.applied_k = k_obs
        else:
            self.held += 1
        return action, p

    def slack(self):
        """Seconds left before the next tick (after the simulator's step, before wait): --view takes its snapshot
        only when it fits in them."""
        return self.t_tick + self.period - time.perf_counter()

    def wait(self, t_step_start):
        """After the simulator's step: sleep to the next tick; a step that ran past it is a miss (the next tick is
        then a whole period from now: no catching up in a burst)."""
        now = time.perf_counter()
        self.step_ms.append((now - t_step_start) * 1e3)
        self.t_tick += self.period
        if now > self.t_tick:
            self.misses += 1
            self.over_ms.append((now - self.t_tick) * 1e3)
            self.t_tick = now
        else:
            time.sleep(self.t_tick - now)

    def summary(self):
        def st(v):
            a = np.asarray(v, float)
            return None if not len(a) else {"median": round(float(np.median(a)), 2),
                                             "p95": round(float(np.percentile(a, 95)), 2),
                                             "max": round(float(a.max()), 2)}
        steps, counts = np.unique(np.asarray(self.lat_steps, int), return_counts=True)
        wall = time.perf_counter() - self._t_start
        return {"ticks": self.ticks, "wall_s": round(wall, 1),
                "sim_over_wall": round(self.ticks * self.period / max(wall, 1e-9), 3),
                "answers": len(self.lat_steps), "latency_steps": {int(s): int(c) for s, c in zip(steps, counts)},
                "latency_ms": st(self.lat_ms), "held": self.held, "braked": self.braked,
                "submitted": self.link.submitted, "sent": self.link.sent, "dropped": self.link.dropped,
                "act_ms": st(self.link.act_ms), "step_ms": st(self.step_ms), "render_miss": self.misses,
                "over_ms": st(self.over_ms)}
