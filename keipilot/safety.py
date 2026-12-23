"""KeiPilot's safety layers and the ego's one piece of memory, without torch (docs/raspi.md).

They sit between the model's plan and the controller, keep state per episode and need only plain numbers, so the ONNX
agent (keipilot/onnx_agent.py) runs them on a Raspberry Pi with numpy and onnxruntime alone. keipilot.agent and
keipilot.data import them from here: every existing import of them still works.
"""
from __future__ import annotations

from keisim.config import CMD_RIGHT, TL_NONE
from keisim.expert import STOP_SIGN_V

# the ego's one piece of memory (memory-input models): how far it has driven since it last stood (v < STAND_V), as
# the expert remembers a stop made at a 止まれ line (keipilot/data.py: how the shards record it)
STAND_V = STOP_SIGN_V
STAND_CAP = 10.0        # [m]: "not stood within the last 10 m"; the distance saturates here


def stand_update(m, v, dt):
    """stand_m after a control step at speed v [m/s] (dt s): 0 while standing, else the distance since then."""
    return 0.0 if v < STAND_V else min(m + v * dt, STAND_CAP)


class BrakeHold:
    """Safety layer between the model and the speed controller. After a firm braking command (target at least
    `dv` below the current speed), the target may rise again only slowly (`rise` m/s per second) for `hold` s.
    A pedestrian lost for a frame or two then no longer turns into a burst of throttle in the middle of a stop;
    braking harder is never limited."""

    def __init__(self, dv=1.5, hold=1.5, rise=0.5):
        self.dv, self.hold, self.rise = dv, hold, rise
        self.reset()

    def reset(self):
        self.left, self.cap = 0.0, None

    def __call__(self, target, v, dt):
        if target < v - self.dv:                         # firm braking: (re)start the hold at this target
            self.left = self.hold
            self.cap = target if self.cap is None else min(self.cap, target)
        elif self.left > 0.0:
            self.left -= dt
            self.cap += self.rise * dt
        if self.left <= 0.0:
            self.cap = None
            return target
        return min(target, self.cap)


class RedHold:
    """Safety layer against creeping over the stop line: while the model's own light head is confident the light
    ahead is red or yellow (`p` or more), the car is (nearly) standing and the model itself only asks for a creep
    (target below `creep` m/s, i.e. it believes it is at the stopping point), the target is held at zero. Far from
    the line the model asks for more than a creep, so pulling up to the line is never blocked.
    start=True (evaluate.py --start_hold, 12-01): any target is held while standing, not only a creep. mc16 (v0.13)
    set off from the line while it read yellow or red itself (6 of its 13 KeiSim red-light runs: it had waited at
    green, the light turned, then whatever it waited for cleared) with targets of 1-6 m/s, which the creep rule lets
    through. With five light classes, a red with a right arrow (class 4) counts as red unless the command is a
    right turn. Pulling up to a red line from a stand (moving up in a queue) is then held too."""

    def __init__(self, p=0.8, v=1.0, creep=1.0, start=False):
        self.p, self.v, self.creep, self.start = p, v, creep, start

    def __call__(self, target, speed, tl_probs, command=None):
        stop_p = float(tl_probs[0] + tl_probs[1])
        if self.start and len(tl_probs) > 4 and command != CMD_RIGHT:
            stop_p += float(tl_probs[4])
        if speed < self.v and (self.start or target < self.creep) and stop_p >= self.p:
            return 0.0
        return target


class YieldHold:
    """Safety layer for giving way, on the model's own yield_tta head (the earliest arrival of a car with priority;
    trained on the frames before the junctions where the ego gives way). While the car is slow (below `v` m/s:
    pulling up to a crossing or creeping into it) and the head says a car arrives within `on` s, the target is held
    at zero until that arrival plus `margin` s, even if the head loses the car in between (it often does as the car
    comes close at the side of the image) or the speed head says go. A hold ends at the earliest arrival read
    during it: a car really coming keeps its arrival time, while a phantom reading that stays the same (a wall read
    as a car always 3.7 s away) would otherwise push the end back for ever. The next short reading starts a new
    hold, but only while the car moves or within `stand` s of coming to a stand: a phantom seen while standing
    would chain holds for ever, and the model's own target already keeps the car waiting for what it sees.
    A hold starts only while the model itself slows down or stands (its target `brake` m/s or more below the speed,
    or below `brake`): the layer keeps a yield the model began until the car it saw has passed, but starts no stop
    on the head alone. Off its training frames (crossings where the ego has priority, scenery) the head often reads
    3-4 s with no car near, most of all while standing, and holds on those readings made 131 of 300 Sapporo routes
    stand longer (11-01). brake None or negative: no such condition (the layer as first evaluated).
    With `none_p` and `after_m`, a hold starts only where the model's light head sees no light (probability of
    "none" at least none_p) and within after_m metres of the ego's last stand (stand_m; it saturates at
    STAND_CAP = 10 m): moving off after a 止まれ or a give-way stop. Even with the yield condition, most holds
    on the grid towns came while slowing in a queue at a light or for a pedestrian, where the head read 1-4 s,
    and standing at the lights grew 2.7x (11-02). None or negative (the default): no such condition."""

    def __init__(self, on=4.0, margin=1.0, v=3.5, stand=4.0, brake=0.5, none_p=-1.0, after_m=-1.0):
        self.on, self.margin, self.v, self.stand = on, margin, v, stand
        self.brake = None if brake is None or brake < 0 else brake
        self.none_p = None if none_p is None or none_p < 0 else none_p
        self.after_m = None if after_m is None or after_m < 0 else after_m
        self.reset()

    def reset(self):
        self.t, self.until, self.stood = 0.0, -1.0, 0.0

    def __call__(self, target, speed, tta, dt, tl_probs=None, stand_m=None):
        self.t += dt
        self.stood = self.stood + dt if speed < 0.1 else 0.0
        if speed < self.v and tta < self.on:
            end = self.t + max(tta, 0.0) + self.margin
            if self.t < self.until:
                self.until = min(self.until, end)
            elif (self.stood <= self.stand and (self.brake is None or target < max(speed - self.brake, self.brake))
                  and (self.none_p is None or float(tl_probs[TL_NONE]) >= self.none_p)
                  and (self.after_m is None or stand_m < self.after_m)):
                self.until = end
        return 0.0 if self.t < self.until else target


def quantile_speed(probs, q):
    """The speed head's probabilities (bins of 1 m/s from 0) read at quantile q: bin k's probability is spread evenly
    over k - 0.5 .. k + 0.5 m/s, and the result is the speed with a share q of it below (never under 0). The mean
    reads a clean two-hot label back exactly; this reads it lower for q under a half (a label of 5.5 m/s as 5.1 at
    0.3). Where the head is of two minds it takes a side, which the mean does not: half on 0 and half on 5 m/s is
    2.5 as a mean and 0.1 here at 0.3, and with only a quarter on 0 it is 3.75 as a mean and 4.6 here - a stop's
    share under q reads as the other speed, above the mean.
    tools/long_report.py's quantile_decode is the same on arrays (docs/longitudinal.md L1 D, L4)."""
    total = float(sum(float(x) for x in probs))
    below = 0.0
    for k, x in enumerate(probs):
        mass = float(x) / total
        if below + mass >= q or k == len(probs) - 1:
            return max(k - 0.5 + (q - below) / max(mass, 1e-9), 0.0)
        below += mass


def speed_decode_q(how):
    """evaluate.py --speed_decode's value -> the quantile (None for the mean, the decode in use): "q30" -> 0.3.
    Quantiles from 10 to 50 % only (one above a half reads a clean label as faster than it is)."""
    if how in (None, "mean"):
        return None
    if isinstance(how, str) and how[:1] == "q" and how[1:].isdigit() and 10 <= int(how[1:]) <= 50:
        return int(how[1:]) / 100.0
    raise ValueError(f"speed_decode is mean or q10 .. q50, not {how!r}")


def apply_safety(p, speed, dt, command, stand_m, hold=None, red_hold=None, yield_hold=None, speed_decode=None):
    """The safety layers on a plan p (KeiPilotAgent.plan's dict), in KeiPilotAgent.act's order; p["target_speed"]
    becomes the held target and, with any layer on, p["target_speed_raw"] keeps the model's own. p["held"]: which
    layers asked for less than the model did at this step (for a display; nothing here reads it).
    speed_decode ("q30", ...; None or "mean": as decoded): before the layers, the model's own target is read again
    from p["speed_probs"] at that quantile (quantile_speed); a stop probability over 0.5 still reads as 0."""
    q = speed_decode_q(speed_decode)
    if q is not None:
        probs = p["speed_probs"]
        p["target_speed"] = 0.0 if float(probs[0]) > 0.5 else quantile_speed(probs, q)
    raw = p["target_speed"]
    held = p["held"] = {"brake": False, "red": False, "yield": False}
    if hold or red_hold or yield_hold:
        p["target_speed_raw"] = raw
    if hold:
        p["target_speed"] = hold(raw, speed, dt)
        held["brake"] = bool(p["target_speed"] < raw)
    if red_hold:     # judged on the model's own target, before the brake hold capped it
        t = red_hold(raw, speed, p["tl_probs"], int(command))
        p["target_speed"] = min(p["target_speed"], t)
        held["red"] = bool(t < raw)
    if yield_hold:
        t = yield_hold(raw, speed, p["yield_tta"], dt, p["tl_probs"], stand_m)
        p["target_speed"] = min(p["target_speed"], t)
        held["yield"] = bool(t < raw)
    return p
