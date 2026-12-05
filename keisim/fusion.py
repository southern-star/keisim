"""The map fitted onto what the car sees (navigation P4a, docs/learned_map.md 4): guidance from a map, corrected.

    env.reset(town_seed=town, via_nav=True, nav_map="road", map_error="shift=5,drop=0.1", guide="fused")
    env.command(), env.target_point(), env.route_input()       # FusedGuidance: as guide="map", corrected

FusedGuidance is MapGuidance (keisim/guidance.py) with a LocalMap (keisim/localmap.py: what the car has seen of the
ground) laid over the map, at every keyframe of it:

- Offset (measure_offset, OffsetFilter): the map's roads as the map has them (map_raster: its lines as wide as its
  roads, its junctions) are slid over the ground seen (cv2.matchTemplate, within MATCH_R m of the estimate), each
  offset weighed by how much of the map's road lies on road seen less how much on other ground (TAU). The weights'
  mean is the measurement and their spread its uncertainty; along a straight road they spread along it, and a
  direction they spread over more than PLATEAU m says nothing (the estimate keeps its value there). A Kalman filter
  keeps the offset from one keyframe to the next (Q_DRIFT per m). Where nothing in the window fits (the best offset
  scores below LOST_SCORE) but something fits well over the whole window (REFIT_SCORE), the offset held is wrong, and
  held too surely for its window to reach the right one: it is forgotten (fuse_offset). The target point and the
  route ahead are taken from the map's line moved back by it, fully within MATCH_HALF m of the car and less and less
  beyond (OFFSET_REACH); the car finds its place on the moved line, so the distance to the destination is measured
  along it.
- Junctions the map does not know (a road it is missing, _find_junctions): road seen more than EXPLAIN_D m from the
  map's roads, leaving the route's road at least BRANCH_OUT m out, as wide as a lane (BRANCH_HALF), at an angle
  (BRANCH_ANGLE, BRANCH_ASPECT), its mouth no wider than BRANCH_SPAN, no junction of the map near (NODE_CLEAR), seen on
  KEEP_HITS keyframes. The guidance gets a junction there (_unknown_junctions) with the route's own turn through it
  (where the map has a bend there, the map's turn between its two roads), labelled as the town labels its turns.
- Exits that are not there (a road on the map the world does not have, _check_ahead): the map's line ahead
  (BAD_FROM..BAD_TO m, not at its junctions and bends) over ground seen that is not road, across the road and half as
  wide again each side (BAD_ACROSS), for BAD_RUN m on end, on KEEP_EXIT keyframes: the map's turn into it is banned
  (as navmap.RoadNavMap._ban_for bans a turn the world could not follow) and `want_ban` set, for the car to plan again
  from where it is (KeiEnv _fused_replan; walk()).

The last two are looked for only while the offset is known across the road (CONF_ACROSS; along it, CONF_SIGMA) and the
route's road around the car lies on road seen (_explained: EXPLAINED within NEAR m): a map put down in the wrong place
shows roads that are not there and misses roads that are.

FusionState carries what was found (the offset, junctions, bans) from one route to the next within an episode (after a
replan). walk(): FusedGuidance (or MapGuidance) along a world route, no driving, as P2's measurements were made
(scripts/guide_walk.py).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import Polyline
from .guidance import TP_PAST_EXIT, TRACK_AHEAD, TRACK_BACK, MapGuidance, guidance_error, route_command
from .localmap import ROAD, UNSEEN, ground_raster
from .navigation import LanePos
from .roadnet import turn_labels

STEP = 2.0               # m between the points of the map's line (as guidance.SHIFT_STEP)
MATCH_R = 25.0           # m: the offset is looked for this far each way from where the filter has it
MATCH_HALF = 40.0        # m: the ground seen this far from the car (each way) is matched
MIN_ROAD = 200           # road cells seen, at least, for a measurement
TAU = 60.0               # cells of match: offsets scoring this much less than the best weigh 1/e as much
SIGMA_MIN, SIGMA_MAX = 0.25, 30.0     # m: a measurement's uncertainty, at least / where it says nothing
OFFSET_REACH = 60.0      # m: beyond where it was measured, the offset counts less and less over this far
PLATEAU = 1.0            # m: a spread wider than this (a straight road's ridge) says nothing in its direction
SIGMA0 = 12.0            # m: the offset's uncertainty before anything is seen
Q_DRIFT = 0.2            # m^2 per m driven: the offset drifts (a map's error changes over ~300 m)
LOST_SCORE = 0.0         # cells of match: the best offset in the window scoring below this (wherever it is put,
#                          more of the map's road on ground seen as not road than on road) ...
REFIT_SCORE = 1000.0     # ... and the best over the whole window this much (some 40 m of a 7 m road; a weaker fit there
#                          may be another road, docs/learned_map.md 4.1): forgotten (fuse_offset)
EXPLAIN_D = 2.0          # m: road seen this far from the map's roads (moved by the offset) is the map's
BRANCH_OUT = 6.0         # m: a junction the map does not know: road seen reaching this far beyond the route's road
BRANCH_SPAN = 30.0       # m: ... and no longer than this along it (wider road all along is not a junction)
BRANCH_MIN = 60          # cells (15 m^2) of it, at least
BRANCH_HALF = 1.5        # m: ... and as wide as a lane somewhere (its widest point this far from its edge)
BRANCH_ANGLE = math.radians(35.0)   # ... leaving the route's road at this angle or more
BRANCH_ASPECT = 0.35     # ... reaching away from it at least this much of its length along it
NODE_CLEAR = 8.0         # m: ... and no junction of the map within its radius + this (+ 2 sigma of the offset)
NEAR = 20.0              # m: the route's road on the map this close to the car ...
EXPLAINED = 0.95         # ... seen as road this much (where seen), or nothing is looked for
CONF_ACROSS = 1.0        # m: nothing is looked for until the offset is known this well one way ...
CONF_SIGMA = 10.0        # ... and this well the other
KEEP_HITS = 2            # keyframes a junction the map does not know is seen on before it is told
KEEP_EXIT = 3            # ... and an exit that is not there, before it is banned (a wrong ban is a detour)
BAD_FROM, BAD_TO = 8.0, 40.0      # m ahead: where the map's line is checked against the ground seen
BAD_RUN = 8.0            # m of the map's line on end over ground seen that is not road: no road there ...
BAD_ACROSS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)   # ... anywhere across it (x its half width; the map's line
#                           may be a few metres off where its error changes fast)
NEAR_JUNCTION = 30.0     # m: walk() counts the command wrong this close to a junction apart
FIT_D = 10.0             # m: the car (moved by the offset) farther than this from its place on the map's line: the
#                          place does not fit (_place)
R_MIN, R_MAX = 5.0, 15.0          # m: radius of a junction the map does not know (from the width of its mouth)


# ---------------------------------------------------------------------- the map in the ground's raster
def road_half_widths(town):
    """{road kind: half width m} of the town's own roads (median), for maps that do not know their roads' widths."""
    by = defaultdict(list)
    for r in town.roads:
        by[r.kind].append(float(r.half_width))
    return {k: float(np.median(v)) for k, v in by.items()}


def edge_half_width(m, e, widths=None):
    """Half width (m) of map m's edge e: the town's road's on a map of the town's own roads, else by its kind."""
    town = m.town
    if m.source == "road" and isinstance(e.way, (int, np.integer)) and 0 <= int(e.way) < len(town.roads):
        return float(town.roads[int(e.way)].half_width)
    widths = widths if widths is not None else road_half_widths(town)
    return widths.get(e.kind, float(np.median(list(widths.values()))) if widths else 3.5)


def map_raster(m):
    """uint8 image (in ground_raster(m.town)'s raster): 1 on map m's roads as the map has them (with its error in
    geometry, m.shift), 0 elsewhere. Cached on the map."""
    got = getattr(m, "_fusion_raster", None)
    if got is not None:
        return got
    R, truth = ground_raster(m.town)
    img = np.zeros(truth.shape, np.uint8)
    widths = road_half_widths(m.town)

    def as_map(p):
        p = np.asarray(p, float)
        return p + m.shift(p) if m.shift is not None else p

    for e in m.edges:
        P = Polyline(e.pts)
        p = as_map(P.interp(np.append(np.arange(0.0, P.length, STEP), P.length)))
        px = np.round(R.to_px(p) * 8.0).astype(np.int32)
        th = max(1, int(round(2.0 * edge_half_width(m, e, widths) / R.res)))
        cv2.polylines(img, [px.reshape(-1, 1, 2)], False, 1, thickness=th, lineType=cv2.LINE_8, shift=3)
    for n, xy in m.node_xy.items():
        if m.deg[n] >= 3:
            c = np.round(R.to_px(as_map(xy)) * 8.0).astype(np.int32)
            cv2.circle(img, (int(c[0]), int(c[1])), int(round(m.node_radius(n) / R.res * 8.0)), 1, -1,
                       lineType=cv2.LINE_8, shift=3)
    m._fusion_raster = img
    return img


def _crop(img, r0, c0, h, w):
    """img[r0:r0+h, c0:c0+w] as float32, zeros where that is outside it."""
    out = np.zeros((h, w), np.float32)
    rs, re, cs, ce = max(0, r0), min(img.shape[0], r0 + h), max(0, c0), min(img.shape[1], c0 + w)
    if rs < re and cs < ce:
        out[rs - r0:re - r0, cs - c0:ce - c0] = img[rs:re, cs:ce]
    return out


# ---------------------------------------------------------------------- the offset
class OffsetFilter:
    """The map's offset at the car (m, town frame: where the map has a point, less where it is), a 2-d Kalman filter
    of a random walk (Q_DRIFT per m driven)."""

    def __init__(self, sigma0=SIGMA0):
        self.sigma0 = float(sigma0)
        self.forget()

    def forget(self):
        """Back to before anything was seen: no offset, sigma0 m each way."""
        self.x = np.zeros(2)
        self.P = np.eye(2) * self.sigma0 ** 2

    def predict(self, ds):
        self.P = self.P + np.eye(2) * Q_DRIFT * max(0.0, float(ds))

    def update(self, z, Rm):
        S = self.P + Rm
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, float) - self.x)
        self.P = (np.eye(2) - K) @ self.P
        self.P = (self.P + self.P.T) / 2.0


def measure_offset(grid, mask, prior, P):
    """(offset m (2,), its covariance (2, 2), best score) of map image `mask` (map_raster) over LocalGrid `grid`,
    looked for within MATCH_R m (and 3 sigma of P) of `prior`; None without enough road seen; (None, None, best score)
    when nothing in the window stands out.

    Every offset in the window is weighed by exp((score - best) / TAU): the offset is their mean and the spread of the
    weights its covariance (with SIGMA_MIN for the cell). Along a straight road the score is the same for any offset
    along it (a ridge), so the weights spread along it; a spread wider than PLATEAU m in a direction (or reaching the
    edge of the window) says nothing in that direction, which gets SIGMA_MAX."""
    res = grid.raster.res
    n = grid.cls.shape[0]
    k = int(round(MATCH_HALF / res))
    a = max(0, n // 2 - k)
    cls = grid.cls[a:a + 2 * k, a:a + 2 * k]
    if int((cls == ROAD).sum()) < MIN_ROAD:
        return None
    w = np.where(cls == ROAD, 1.0, np.where(cls == UNSEEN, 0.0, -1.0)).astype(np.float32)
    t_r0, t_c0 = grid.r0 + a, grid.c0 + a
    h, wd = w.shape
    sig = float(np.sqrt(np.max(np.linalg.eigvalsh(P))))
    K = int(math.ceil(min(MATCH_R, 3.0 * sig + 2.0) / res))                 # half window, in cells
    dr0, dc0 = int(round(-prior[1] / res)), int(round(prior[0] / res))
    img = _crop(mask, t_r0 + dr0 - K, t_c0 + dc0 - K, h + 2 * K, wd + 2 * K)
    sc = cv2.matchTemplate(img, w, cv2.TM_CCORR).astype(float)
    best = float(sc.max())
    p = np.exp((sc - best) / TAU)
    p /= p.sum()
    ii, jj = np.mgrid[0:sc.shape[0], 0:sc.shape[1]]
    ox, oy = (dc0 - K + jj) * res, -(dr0 - K + ii) * res
    mean = np.array([(p * ox).sum(), (p * oy).sum()])
    dx, dy = ox - mean[0], oy - mean[1]
    cov = np.array([[(p * dx * dx).sum(), (p * dx * dy).sum()], [(p * dx * dy).sum(), (p * dy * dy).sum()]])
    edge = p[:2].sum() + p[-2:].sum() + p[2:-2, :2].sum() + p[2:-2, -2:].sum()
    lam, V = np.linalg.eigh(cov)
    lam = lam + SIGMA_MIN ** 2
    vague = lam > PLATEAU ** 2
    if edge > 0.05:
        vague[-1] = True                  # the weights run off the window: the widest direction is unknown
    if vague.all():
        return None, None, best
    lam[vague] = SIGMA_MAX ** 2
    info = V[:, ~vague]
    prior = np.asarray(prior, float)
    mean = prior + info @ (info.T @ (mean - prior))          # nothing said along the rest
    return mean, V @ np.diag(lam) @ V.T, best


def fuse_offset(filt, grid, mask, refit=True):
    """The offset measured on LocalGrid `grid` (measure_offset of map image `mask`) put into OffsetFilter `filt`.
    Where the best offset in the window scores below LOST_SCORE, nothing there fits. If something fits well over the
    whole window as before anything was seen (MATCH_R around no offset; its best REFIT_SCORE or more), the offset held
    is wrong, and held too surely for its window (3 sigma) to reach the right one (a far ground seen wrong pulled it
    off, and the next measurements, in a narrow window, only kept it there): the filter forgets it and takes that
    measurement. If nothing fits well there either, it is the map that is wrong here (a road the town does not have),
    not the offset (a weak fit there is another road; docs/learned_map.md 4.1): measured as always. refit=False never
    forgets (the fleet's drives, memory.learn_drive). Returns (measured, forgotten)."""
    meas = measure_offset(grid, mask, filt.x, filt.P)
    forgot = False
    if refit and meas is not None and meas[2] < LOST_SCORE:
        fresh = OffsetFilter(filt.sigma0)
        again = measure_offset(grid, mask, fresh.x, fresh.P)
        if again is not None and again[2] >= REFIT_SCORE:
            filt.forget()
            meas, forgot = again, True
    if meas is None or meas[0] is None:
        return False, forgot
    filt.update(meas[0], meas[1])
    return True, forgot


# ---------------------------------------------------------------------- what is found, kept over replans
@dataclass
class FusionState:
    """What the fusion has found in an episode: the offset filter, junctions the map does not know ({key: [x, y,
    radius, hits]}), the turns banned for exits that are not there, and a log of what was done (found)."""
    offset: OffsetFilter = field(default_factory=OffsetFilter)
    junctions: dict = field(default_factory=dict)
    bans: set = field(default_factory=set)
    ban_hits: dict = field(default_factory=lambda: defaultdict(int))
    found: list = field(default_factory=list)
    forgot: list = field(default_factory=list)       # [car xy] where the offset was forgotten (fuse_offset)
    last_xy: tuple | None = None
    measurements: int = 0
    samples: list = field(default_factory=list)      # [(car xy, offset, covariance)] where known across (memory)


class FusedGuidance(MapGuidance):
    """MapGuidance from NavRoute `nav` on map `nav_map`, fitted onto LocalMap `local_map` (module docstring). shift:
    the map's ShiftField (its error in geometry, as the map has its roads); state: a FusionState to carry on with."""

    def __init__(self, nav, nav_map, local_map, shift=None, state=None, memory=None):
        super().__init__(nav, shift)
        self.m = nav_map
        self.lm = local_map
        self.st = state if state is not None else FusionState()
        if memory is not None and state is None:
            self.remember(memory)
        self.mask = map_raster(nav_map)
        self.want_ban = None
        self._plan_cache = {}
        self.uc = None           # the car's arc length on the plan's path, placed on the map's line moved by the offset
        self.s_line = None       # ... and on that line itself
        self.s_far = None        # ... the furthest on it the car has been placed, and the metres driven then (_place)
        self.lost = False        # the car's place on the line did not fit at the last step (FIT_D)
        self._odo, self._odo_far, self._xy = 0.0, 0.0, None

    def remember(self, memory):
        """Start with the junctions a MapMemory has (keisim/memory.py) that the map does not (no junction of its
        within its radius + NODE_CLEAR), as if seen already."""
        nodes = [(np.asarray(self.m.node_xy[n], float), self.m.node_radius(n)) for n in self.m.node_xy
                 if self.m.deg[n] >= 3]
        for x, y, r, h in memory.junctions:
            p = np.array([x, y])
            if any(float(np.hypot(*(q + (self.shift(q) if self.shift is not None else 0.0) - p))) < rq + NODE_CLEAR
                   for q, rq in nodes):
                continue
            key = ("memory", round(x, 1), round(y, 1))
            self.st.junctions[key] = [float(x), float(y), float(r), KEEP_HITS, float(h)]

    # ------------------------------------------------------------ the plan's line as the map has it
    def _plan_line(self):
        """(path s of its points, Polyline of the map's line as the map has it, per-piece (path s end, half width))."""
        if self.i not in self._plan_cache:
            P = self.plan.path
            S = np.append(np.arange(0.0, P.length, STEP), P.length)
            V = P.interp(S)
            if self.shift is not None:
                V = V + self.shift(V)
            keep = np.concatenate([[True], np.hypot(*np.diff(V, axis=0).T) > 1e-9])
            ends, hws, s = [], [], 0.0
            widths = road_half_widths(self.m.town)
            for a, s_a, s_b in self.plan.pieces:
                s += s_b - s_a
                ends.append(s)
                hws.append(edge_half_width(self.m, self.m.edges[self.m.arc_edge[a]], widths))
            self._plan_cache[self.i] = (S[keep], Polyline(V[keep]), np.array(ends), np.array(hws))
        return self._plan_cache[self.i]

    def _path_s(self, s_line):
        """Path s of arc length s_line on the map's line."""
        S, L, _, _ = self._plan_line()
        k = np.clip(np.searchsorted(L.s, s_line, side="right") - 1, 0, len(S) - 2)
        t = (np.asarray(s_line) - L.s[k]) / np.maximum(L.s[k + 1] - L.s[k], 1e-9)
        return S[k] + np.clip(t, 0.0, 1.0) * (S[k + 1] - S[k])

    def corrected(self, s):
        """Town-frame points of the plan's path at path s, as the map has them, moved back by the offset."""
        p = self.plan.path.interp(s)
        if self.shift is not None:
            p = p + self.shift(p)
        return p - self.st.offset.x

    def _moved(self, p):
        """Points as the map has them, moved back by the offset: fully within MATCH_HALF m of the car (where it was
        measured), less and less beyond (OFFSET_REACH: a map's error changes over a few hundred metres)."""
        p = np.asarray(p, float)
        o = self.st.offset.x
        car = np.asarray(self.st.last_xy if self.st.last_xy is not None else p, float)
        d = np.hypot(*np.moveaxis(p - o - car, -1, 0))
        w = np.exp(-(np.maximum(0.0, d - MATCH_HALF) / OFFSET_REACH) ** 2)
        return p - np.asarray(w)[..., None] * o

    def half_width(self, s):
        _, _, ends, hws = self._plan_line()
        return float(hws[min(int(np.searchsorted(ends, s)), len(hws) - 1)])

    # ------------------------------------------------------------ every step
    def update(self, xy, s, yaw=None):
        i0 = self.i
        super().update(xy, s)
        if self.i != i0:
            self.uc = self.s_line = self.s_far = None
            self.lost = False
        xy = np.asarray(xy, float)
        if yaw is not None:
            if self.st.last_xy is not None:
                self.st.offset.predict(math.hypot(xy[0] - self.st.last_xy[0], xy[1] - self.st.last_xy[1]))
            self.st.last_xy = (float(xy[0]), float(xy[1]))
            if self.lm.observe((xy[0], xy[1], yaw)):
                self._place(xy)
                self._fuse((xy[0], xy[1], yaw))
        self._place(xy)

    def _place(self, xy):
        """The car's place on the map's line (s_line, uc): where xy moved by the offset projects, from TRACK_BACK to
        TRACK_AHEAD m of where it was (10 m more each way: a new offset moves it). Where that place does not fit (the
        car more than FIT_D m from it: the offset was wrong, and on a route that bends back on itself it may have
        drawn the place back onto the road before the bend), it is looked for up to as far on as the car may have got:
        the furthest it was placed and the metres driven since. Without that, a place drawn back to the route's start
        stays there once the car has driven more than TRACK_AHEAD m on."""
        _, L, _, _ = self._plan_line()
        xy = np.asarray(xy, float)
        if self._xy is not None:
            self._odo += float(np.hypot(*(xy - self._xy)))
        self._xy = xy
        q = xy + self.st.offset.x
        if self.s_line is None:
            lo, hi = 0.0, 60.0
        else:
            lo, hi = self.s_line - TRACK_BACK - 10.0, self.s_line + TRACK_AHEAD + 10.0
            if self.lost:
                hi = max(hi, self.s_far + TRACK_AHEAD + 10.0 + self._odo - self._odo_far)
        hi = min(L.length, hi)
        self.s_line, _ = L.project(q, min(max(0.0, lo), hi), hi)
        self.lost = float(np.hypot(*(q - L.interp(self.s_line)))) > FIT_D
        if self.s_far is None or self.s_line > self.s_far:
            self.s_far, self._odo_far = self.s_line, self._odo
        self.uc = float(self._path_s(self.s_line))

    def _fuse(self, pose):
        g = self.lm.grid(pose)
        st = self.st
        measured, forgot = fuse_offset(st.offset, g, self.mask)
        if forgot:
            st.forgot.append([round(float(pose[0]), 1), round(float(pose[1]), 1)])
        if measured:
            st.measurements += 1
            if float(np.sqrt(np.linalg.eigvalsh(st.offset.P)[0])) < CONF_ACROSS:
                st.samples.append(((float(pose[0]), float(pose[1])), st.offset.x.copy(), st.offset.P.copy()))
        if self._confident() and self._explained(g) >= EXPLAINED:
            self._find_junctions(g)
            self._check_ahead(g, pose)

    # ------------------------------------------------------------ junctions the map does not know
    def _confident(self):
        """The offset is known well enough to look for what the map is missing: across the road to CONF_ACROSS m
        (along it, to CONF_SIGMA m: on a long straight road nothing says where along it the map sits)."""
        st = self.st
        sd = np.sqrt(np.linalg.eigvalsh(st.offset.P))
        return st.measurements >= 3 and float(sd[0]) < CONF_ACROSS and float(sd[1]) < CONF_SIGMA

    def _map_near(self, g):
        """bool (n, n): the map's roads (moved back by the offset) on LocalGrid g, widened by EXPLAIN_D."""
        res = g.raster.res
        o = self.st.offset.x
        n = g.cls.shape[0]
        mm = _crop(self.mask, g.r0 + int(round(-o[1] / res)), g.c0 + int(round(o[0] / res)), n, n) > 0
        k = int(math.ceil(EXPLAIN_D / res))
        return cv2.dilate(mm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0

    def _explained(self, g):
        """How well the map (moved back by the offset) sits on the ground where the car is: the share of the route's
        road within NEAR m of the car on the map (across most of its width; not at its junctions and bends, whose
        corners the map's line cuts) seen as road. The car is on that road, so it is there. Below EXPLAINED the map
        does not sit on the ground here (its error changes too fast, or the offset is wrong) and nothing is looked
        for. (Roads of the map elsewhere that the world does not have do not count: they are what is looked for.)"""
        if self.uc is None:
            return 0.0
        P = self.plan.path
        us = np.arange(max(0.0, self.uc - NEAR), min(P.length, self.uc + NEAR), 1.0)
        for t in self.plan.turns:
            us = us[np.abs(us - t[4]) > self.m.node_radius(t[1]) + 3.0]
        if len(us) < 10:
            return 0.0
        c = self.corrected(us)
        h = P.heading(us)
        nrm = np.stack([-np.sin(h), np.cos(h)], -1)
        hw = np.array([self.half_width(u) for u in us])
        k = np.concatenate([g.at(c + nrm * (f * hw)[:, None]) for f in (-0.6, -0.3, 0.0, 0.3, 0.6)])
        seen = k != UNSEEN
        if seen.sum() < 20:
            return 0.0
        return float((k[seen] == ROAD).sum() / seen.sum())

    def _chord(self, s0, s1):
        q = self.plan.path.interp(np.array([max(0.0, s0), max(0.0, s1)]))
        return math.atan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0])

    def _find_junctions(self, g):
        res = g.raster.res
        o = self.st.offset.x
        extra = ((g.cls == ROAD) & ~self._map_near(g)).astype(np.uint8)    # road the map (moved back) does not have
        if extra.sum() < BRANCH_MIN:
            return
        cnt, lab, stats, _ = cv2.connectedComponentsWithStats(extra, connectivity=8)
        _, L, _, _ = self._plan_line()
        s_car = self.s_line if self.s_line is not None else 0.0
        lo, hi = max(0.0, s_car - 10.0), min(L.length, s_car + 60.0)
        nodes = [(np.asarray(xy, float), self.m.node_radius(nd)) for nd, xy in self.m.node_xy.items()
                 if self.m.deg[nd] >= 3]
        sd_max = float(np.sqrt(np.linalg.eigvalsh(self.st.offset.P).max()))
        for c in range(1, cnt):
            if stats[c, cv2.CC_STAT_AREA] < BRANCH_MIN:
                continue
            x0, y0, w, h = (int(stats[c, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH,
                                                       cv2.CC_STAT_HEIGHT))
            blob = (lab[y0:y0 + h, x0:x0 + w] == c).astype(np.uint8)
            if cv2.distanceTransform(np.pad(blob, 1), cv2.DIST_L2, 3).max() * res < BRANCH_HALF:
                continue                          # a strip, not a road (the map's edge a little off)
            rr, cc = np.nonzero(lab == c)
            pts = g.xy(rr, cc)
            sl, d = _project_many(L, pts + o, lo, hi)
            us = self._path_s(sl)
            hw = np.array([self.half_width(u) for u in us[::max(1, len(us) // 20)]]).mean()
            mouth = d <= hw + EXPLAIN_D + 2.0
            if not mouth.any() or d.max() < hw + BRANCH_OUT:
                continue
            span = float(us[mouth].max() - us[mouth].min())
            if span > BRANCH_SPAN or float(us[mouth].mean()) < self.uc + 2.0:
                continue
            if d.max() - d.min() < BRANCH_ASPECT * (us.max() - us.min()):
                continue                          # along the road more than away from it: the map a little off
            u_j = float(us[mouth].mean())
            p_j = self.corrected(u_j)
            near_node = False
            for xy, r in nodes:
                q = xy + (self.shift(xy) if self.shift is not None else 0.0) - o
                if float(np.hypot(*(q - p_j))) < r + NODE_CLEAR + 2.0 * sd_max:
                    near_node = True
                    break
            if near_node:
                continue
            r_j = float(np.clip(span / 2.0 + 1.0, R_MIN, R_MAX))
            far = pts[d >= hw + BRANCH_OUT - 1.0].mean(0)
            h_b = math.atan2(far[1] - p_j[1], far[0] - p_j[0])          # the road seen leaving, town frame
            dh_b = _wrap(h_b - self._chord(u_j - r_j - 10.0, u_j - r_j))
            if abs(dh_b) < BRANCH_ANGLE or abs(dh_b) > math.pi - BRANCH_ANGLE:
                continue                          # a road leaves at an angle
            key = (int(round(p_j[0] / 4.0)), int(round(p_j[1] / 4.0)))
            rec = self.st.junctions.setdefault(key, [float(p_j[0]), float(p_j[1]), r_j, 0, h_b])
            rec[2], rec[4] = r_j, h_b
            rec[3] += 1
            if rec[3] == KEEP_HITS:
                self.st.found.append({"kind": "junction", "pos": [round(float(v), 1) for v in p_j],
                                      "ahead": round(u_j - self.uc, 1)})

    def _unknown_junctions(self):
        """[(path s, turn, radius)] of the junctions found that lie on the plan's path. The turn is the route's
        there: at a node the map has as a bend (the road it is missing left it with 2), the map's own turn between
        its two roads; else from the path's heading before and after. Labelled as the town labels its turns, with the
        road seen leaving there as the other exit."""
        out = []
        _, L, _, _ = self._plan_line()
        bends = [(t[4], t[0], t[2], self.m.node_radius(t[1])) for t in self.plan.turns if t[3] is None]
        for x, y, r, hits, h_b in self.st.junctions.values():
            if hits < KEEP_HITS:
                continue
            sl, lat = L.project(np.array([x, y]) + self.st.offset.x)     # onto the map's line as the map has it
            if abs(lat) > 6.0:
                continue
            u = float(self._path_s(sl))
            near = [b for b in bends if abs(b[0] - u) <= b[3] + NODE_CLEAR]
            if near:
                u_n, a, b, r = min(near, key=lambda b: abs(b[0] - u))
                u, dh = u_n, _wrap(self.m._h_out[b] - self.m._h_in[a])
            else:
                dh = _wrap(self._chord(u + r, u + r + 10.0) - self._chord(u - r - 10.0, u - r))
            dh_b = _wrap(h_b - self._chord(u - r - 10.0, u - r))
            out.append((u, turn_labels([dh, dh_b], self.m._rule)[0], r))
        return out

    # ------------------------------------------------------------ exits that are not there
    def _check_ahead(self, g, pose):
        if self.uc is None:
            return
        P = self.plan.path
        us = np.arange(self.uc + BAD_FROM, min(self.uc + BAD_TO, P.length - 1.0), 1.0)
        if len(us) < BAD_RUN:
            return
        c = self.corrected(us)
        h = P.heading(us)
        nrm = np.stack([-np.sin(h), np.cos(h)], -1)
        bad = np.ones(len(us), bool)
        hw = np.array([self.half_width(u) for u in us])
        for f in BAD_ACROSS:
            k = g.at(c + nrm * (f * hw)[:, None])
            bad &= (k != UNSEEN) & (k != ROAD)
        for t in self.plan.turns:                # the map's line cuts the corners of its junctions and bends
            bad &= np.abs(us - t[4]) > self.m.node_radius(t[1]) + 3.0
        run = 0
        for idx in range(len(us)):
            run = run + 1 if bad[idx] else 0
            if run >= BAD_RUN:
                u_bad = float(us[idx - run + 1])
                ban = self.m._ban_for(self.plan, "road", u_bad)
                if ban is None or ban in self.st.bans:
                    return
                self.st.ban_hits[ban] += 1
                if self.st.ban_hits[ban] >= KEEP_EXIT:
                    self.st.bans.add(ban)
                    node = self.m.arc_to[ban[0]] if isinstance(ban, tuple) else None
                    at = self.m.node_xy[node] if node is not None else None
                    self.want_ban = ban
                    self.st.found.append({"kind": "no_exit", "ban": [int(v) for v in ban] if isinstance(ban, tuple)
                                          else int(ban), "ahead": round(u_bad - self.uc, 1),
                                          **({"node_d": round(float(np.hypot(pose[0] - at[0], pose[1] - at[1])), 1)}
                                             if at is not None else {})})
                return

    # ------------------------------------------------------------ what the model gets
    def next_decision(self):
        u = 0.0 if self.u is None else self.u
        decs = sorted(list(self.plan.decisions) + self._unknown_junctions(), key=lambda d: d[0])
        for d in decs:
            if d[0] + d[2] > u + 0.5:
                return d
        return None

    def target_point_world(self, true=False):
        if true:
            return super().target_point_world(true=True)
        P = self.plan.path
        d = self.next_decision()
        q = P.interp(P.length if d is None else min(d[0] + d[2] + TP_PAST_EXIT, P.length))
        return self._moved(q + self.shift(q) if self.shift is not None else q)

    def route_ahead(self, ds, true=False):
        if true:
            return super().route_ahead(ds, true=True)
        _, L, _, _ = self._plan_line()
        s0 = 0.0 if self.s_line is None else self.s_line
        return self._moved(L.interp(np.minimum(s0 + np.asarray(ds, float), L.length)))

    def goal_dist(self, true=False):
        if true:
            return super().goal_dist(true=True)
        _, L, _, _ = self._plan_line()
        return max(0.0, L.length - (0.0 if self.s_line is None else self.s_line))


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _project_many(L, pts, s_lo, s_hi):
    """(arc length on Polyline L, distance from it) of many points, on its stretch s_lo..s_hi."""
    i0 = max(0, int(np.searchsorted(L.s, s_lo, side="right")) - 1)
    i1 = min(len(L.seg_len), int(np.searchsorted(L.s, s_hi, side="right")) + 1)
    if i1 <= i0:
        i1 = min(len(L.seg_len), i0 + 1)
    a, d, ln = L.pts[i0:i1], L.seg_dir[i0:i1], L.seg_len[i0:i1]
    rel = pts[:, None, :] - a[None]
    t = np.clip((rel * d[None]).sum(-1), 0.0, ln[None])
    q = a[None] + d[None] * t[..., None]
    dist = np.hypot(*(q - pts[:, None, :]).transpose(2, 0, 1))
    k = np.argmin(dist, 1)
    idx = np.arange(len(pts))
    return L.s[i0 + k] + t[idx, k], dist[idx, k]


# ---------------------------------------------------------------------- measuring without driving
def walk(town, nr, nav_map, guide="fused", step=1.0, local_map=None, max_replans=10, memory=None):
    """Guidance (guide 'map': MapGuidance; 'fused': FusedGuidance with an OracleLocalMap) along NavRoute nr's world
    route, no driving (the car on the route's lane, step m at a time), as KeiEnv would give it; replanned from where
    the car is when the fusion bans an exit (as KeiEnv._fused_replan). Returns a dict: per step arrays 'tp' (target
    point m from the world route's), 'angle' (deg), 'cmd' (the commands differ), 'near' (the world route's next
    junction with a choice is within NEAR_JUNCTION m: where the command decides the turn), 'pts' (mean m of the route
    ahead from the world route's, at the same distances), 'goal' (m off in the distance to the destination), 'offset'
    (m off in the map's offset: the one used, less the map's true error at the car); 'replans' (what was banned,
    where), 'found', 'forgot' (where the offset was forgotten, fuse_offset), 'length' (m driven to the destination)."""
    from .config import ROUTE_PTS, ROUTE_STEP
    from .localmap import OracleLocalMap
    ds = ROUTE_STEP * np.arange(1, ROUTE_PTS + 1)
    shift = nav_map.shift
    if guide == "fused":
        lm = local_map if local_map is not None else OracleLocalMap(town)
        g = FusedGuidance(nr, nav_map, lm, shift, memory=memory)
    else:
        g = MapGuidance(nr, shift)
    rows, replans, done, route = [], [], 0.0, nr.route
    s = route.s_start
    while True:
        r = route
        if s >= r.s_end:
            break
        xy = r.poly.interp(s)
        yaw = float(r.poly.heading(s))
        if guide == "fused":
            g.update(xy, s, yaw)
        else:
            g.update(xy, s)
        tp_w = r.target_point_world(s)
        d, ang = guidance_error(g.target_point_world(), tp_w, xy)
        wp = r.poly.interp(np.minimum(s + ds, r.s_end))
        gp = g.route_ahead(ds)
        true_off = shift(xy) if shift is not None else np.zeros(2)
        used = g.st.offset.x if guide == "fused" else (true_off if shift is not None else np.zeros(2))
        j = r.next_decision(s)
        near = j is not None and j["s_in"] < r.s_end and j["s_in"] - s <= NEAR_JUNCTION
        rows.append((d, ang, g.command() != route_command(r, s), float(np.hypot(*(gp - wp).T).mean()),
                     abs(g.goal_dist() - (r.s_end - s)), float(np.hypot(*(used - true_off))), near))
        if guide == "fused" and g.want_ban is not None:
            lane = town.lanes[r.lane_at(s)]
            if lane.kind == "road" and len(replans) < max_replans:
                nr2 = nav_map.plan(LanePos(lane.id, r.local_s(s)), nr.goal, bans=set(g.st.bans), ahead=0.0)
                replans.append({"pos": [round(float(v), 1) for v in xy], "ok": nr2 is not None})
                g.want_ban = None
                if nr2 is not None:
                    done += s - r.s_start
                    nr, route = nr2, nr2.route
                    g = FusedGuidance(nr2, nav_map, g.lm, shift, g.st)
                    s = route.s_start
                    continue
        s += step
    if memory is not None:                   # what the trip found, remembered (keisim/memory.py)
        memory.absorb(nav_map, g.st if guide == "fused" else None, nr, route.s_end)
    a = np.asarray(rows, float).reshape(-1, 7)
    return {"tp": a[:, 0], "angle": a[:, 1], "cmd": a[:, 2], "pts": a[:, 3], "goal": a[:, 4], "offset": a[:, 5],
            "near": a[:, 6] > 0,
            "replans": replans, "found": list(g.st.found) if guide == "fused" else [],
            "forgot": list(g.st.forgot) if guide == "fused" else [],
            "length": done + route.s_end - route.s_start}
