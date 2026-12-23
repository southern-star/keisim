"""Low-level controllers shared by the privileged expert and the learned agent.

The expert and the model output the same kind of plan (a path in the ego frame
and a target speed); using the exact same controllers for both guarantees that
a perfect prediction reproduces the expert's driving.
"""
from __future__ import annotations

import collections
import math

import numpy as np

from .vehicle import EgoVehicle


class PurePursuit:
    def __init__(self, wheelbase=EgoVehicle.WHEELBASE, lr=EgoVehicle.LR, max_steer=EgoVehicle.MAX_STEER,
                 k=0.45, ld_min=3.5, ld_max=11.0):
        self.L, self.lr, self.max_steer = wheelbase, lr, max_steer
        self.k, self.ld_min, self.ld_max = k, ld_min, ld_max

    def lookahead(self, v):
        return float(np.clip(self.ld_min + self.k * v, self.ld_min, self.ld_max))

    def __call__(self, path, v):
        """path: (N,2) points in the ego frame (x fwd, y left), ordered by distance."""
        path = np.asarray(path, float)
        # reference = rear axle
        pts = path + np.array([self.lr, 0.0])
        pts = np.concatenate([[[0.0, 0.0]], pts], 0)
        d = np.hypot(pts[:, 0], pts[:, 1])
        ld = self.lookahead(v)
        idx = np.nonzero(d >= ld)[0]
        if len(idx) == 0:
            tgt = pts[-1]
        else:
            i = idx[0]
            a, b = pts[i - 1], pts[i]
            da, db = d[i - 1], d[i]
            t = (ld - da) / max(db - da, 1e-6)
            tgt = a + (b - a) * np.clip(t, 0, 1)
        l2 = max(float(tgt @ tgt), 1e-3)
        curv = 2.0 * tgt[1] / l2
        delta = math.atan(curv * self.L)
        return float(np.clip(delta / self.max_steer, -1.0, 1.0))


class SpeedController:
    """Inverse-dynamics feed-forward + PI feedback on speed (asymmetric gains).
    Two options of the longitudinal investigation (docs/longitudinal.md L2), both off by default (the controller as
    it always was):
    jerk = (j_up, j_dn, a_pass) in m/s^3, m/s^3, m/s^2: while the wanted acceleration is above -a_pass, it moves at
      most +j_up * dt / -j_dn * dt from the last step's. Braking of a_pass or harder passes as it is (a hard stop is
      never softened), and so does the full brake that holds the car at a stand; the next start ramps up from 0.
      A fourth value j_rel (m/s^3) is the rate at which braking is let go: while the last step's wanted acceleration
      is below zero, the wanted one rises at most j_rel * dt, and to no more than j_up * dt above zero. Without it the
      brake comes off at j_up like any rise (from 4 m/s^2 at 3 m/s^3: 1.3 s in which the car loses 2.7 m/s it was
      not asked to lose; docs/longitudinal.md L3).
    soft_stop = (v_soft, a_soft, v_hold) in m/s, m/s^2, m/s: with a target of zero (below 0.05 m/s) the car brakes
      at max(a_soft, 2 v) below v_soft instead of max(4.0, 2 v), and the full brake that holds it comes below v_hold
      instead of 0.3 m/s. At v_soft and above (told to stop while still driving) nothing changes."""

    V_HOLD, A_STOP = 0.3, 4.0        # a target of zero: full brake below V_HOLD m/s, else at least A_STOP m/s^2

    def __init__(self, kp_acc=1.5, kp_dec=3.0, ki=0.3, a_max=2.5, b_max=6.5, jerk=None, soft_stop=None):
        self.kp_acc, self.kp_dec, self.ki = kp_acc, kp_dec, ki
        self.a_max, self.b_max = a_max, b_max
        self.jerk, self.soft_stop = jerk, soft_stop
        self.i = 0.0
        self.a_prev = 0.0            # the wanted acceleration of the last step (the jerk limit starts from it)

    def reset(self):
        self.i = 0.0
        self.a_prev = 0.0

    def __call__(self, target, v, dt):
        if target < 0.05:
            self.i = 0.0
            v_soft, a_soft, v_hold = self.soft_stop or (0.0, self.A_STOP, self.V_HOLD)
            if v < v_hold:
                self.a_prev = 0.0
                return 0.0, 1.0
            a_des = -min(self.b_max, max(a_soft if v < v_soft else self.A_STOP, 2.0 * v))
        else:
            e = target - v
            self.i = float(np.clip(self.i + e * dt, -2.0, 2.0))
            kp = self.kp_acc if e > 0 else self.kp_dec
            a_des = float(np.clip(kp * e + self.ki * self.i, -self.b_max, self.a_max))
        if self.jerk is not None:
            j_up, j_dn, a_pass = self.jerk[:3]
            if a_des > -a_pass:
                up = self.a_prev + j_up * dt
                if len(self.jerk) > 3 and self.a_prev < 0.0:          # letting the brake go, at its own rate
                    up = min(self.a_prev + self.jerk[3] * dt, j_up * dt)
                a_des = min(max(a_des, self.a_prev - j_dn * dt), up)
            self.a_prev = a_des
        res = EgoVehicle.resistance(v)
        need = a_des + res
        if need >= 0:
            return float(np.clip(need / EgoVehicle.max_accel(v), 0.0, 1.0)), 0.0
        return 0.0, float(np.clip(-need / EgoVehicle.B_MAX, 0.0, 1.0))


class PlanFollower:
    """(path, target speed) -> (steer, throttle, brake)."""

    def __init__(self):
        self.pp = PurePursuit()
        self.sc = SpeedController()

    def reset(self):
        self.sc.reset()

    def __call__(self, path, target_speed, v, dt):
        steer = self.pp(path, v)
        thr, brk = self.sc(target_speed, v, dt)
        return np.array([steer, thr, brk])



class Delay:
    """A FIFO of `n` control steps between a driver's decisions and the car (evaluate.py --expert_delay: the expert's
    decisions arrive as late as a driving model's). Until the first one comes through it gives `fill`."""

    def __init__(self, n, fill):
        self.n = int(n)
        self.q = collections.deque(fill for _ in range(self.n))

    def __call__(self, x):
        if not self.n:
            return x
        self.q.append(x)
        return self.q.popleft()
