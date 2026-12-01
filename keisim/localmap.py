"""What the car has seen of the ground around it, as a top-down grid (navigation P4, docs/learned_map.md 3).

    lm = OracleLocalMap(town)
    lm.observe(pose)                     # every step: a keyframe every KEY_STEP m / KEY_TURN of turning
    g = lm.grid(pose)                    # LocalGrid: classes (UNSEEN, ROAD, WALK, OTHER, SOLID) around the car

The grid is the town's own raster (ground_raster: GROUND_RES m cells, axis-aligned to the town's frame) cut around
the car, so that a map drawn into the same raster (keisim/fusion.py) lines up with it cell for cell. A cell holds what
was last seen there by one of the last KEYS keyframes, or UNSEEN.

OracleLocalMap sees the town's true ground (ground_raster: its roads, junctions, sidewalks and buildings, as
render/maptex.py draws them) where the cameras would: the front half (the rig's wide camera covers 180 degrees) out to
SEE_RANGE m, not the BLIND_R m around the car the cameras do not see, and not behind a building (rays cast over the
buildings' footprints). Other cars and people hide nothing from it. The builders from the cameras (KeiView's true depth
and labels, a model's seg and depth: P4c) are to give the same LocalGrid.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import box_corners
from .roadnet import Raster

GROUND_RES = 0.5          # m per cell
UNSEEN, ROAD, WALK, OTHER, SOLID = 0, 1, 2, 3, 4    # SOLID: not ground (a building)
CLASS_NAMES = ("unseen", "road", "walk", "other", "solid")
PAD = 40.0                # m of raster around the town's bbox
SEE_RANGE = 40.0          # m: the ground is seen this far
BLIND_R = 3.0             # m: ... but not this close to the car (below the cameras)
FOV = math.radians(180.0)
RAY_STEP = math.radians(0.5)
KEY_STEP = 2.0            # m driven between keyframes
KEY_TURN = math.radians(10.0)
KEYS = 40                 # keyframes remembered (as ReconView's S4 ring)
HALF = 50.0               # m: LocalGrid reaches this far from the car each way


def ground_raster(town):
    """(Raster, uint8 image of ROAD / WALK / OTHER / SOLID) of the town's true ground, cached on the town."""
    got = getattr(town, "_ground_raster", None)
    if got is not None:
        return got
    x0, y0, x1, y1 = town.bbox
    R = Raster((x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD), GROUND_RES)
    img = np.full((R.H, R.W), OTHER, np.uint8)
    for road in town.roads:
        R.fill(img, town.road_polygon(road, road.walk_outer), WALK)
    for J in town.junctions:
        R.fill(img, J.walk_poly, WALK)
    for poly in town.conn_walk_polys:
        R.fill(img, poly, WALK)
    for road in town.roads:
        R.fill(img, town.road_polygon(road, road.half_width), ROAD)
    for J in town.junctions:
        R.fill(img, J.road_poly, ROAD)
    for poly in town.conn_road_polys:
        R.fill(img, poly, ROAD)
    if town.buildings:
        b = town.buildings
        corners = box_corners([v["x"] for v in b], [v["y"] for v in b], [v["yaw"] for v in b],
                              [v["l"] for v in b], [v["w"] for v in b])
        for c in corners:
            R.fill(img, c, SOLID)
    town._ground_raster = (R, img)
    return town._ground_raster


@dataclass
class LocalGrid:
    """Classes (n, n) of the cells around the car: rows r0.. r0+n, columns c0.. c0+n of `raster` (row 0 north)."""
    cls: np.ndarray
    r0: int
    c0: int
    raster: Raster

    def xy(self, rows, cols):
        """Town-frame centres of cells (rows, cols of this grid)."""
        R = self.raster
        return np.stack([R.x0 + (self.c0 + np.asarray(cols) + 0.5) * R.res,
                         R.y1 - (self.r0 + np.asarray(rows) + 0.5) * R.res], -1)

    def at(self, pts):
        """The classes at town-frame points (UNSEEN outside the grid)."""
        px = self.raster.to_px(pts)
        c = np.floor(px[..., 0]).astype(int) - self.c0
        r = np.floor(px[..., 1]).astype(int) - self.r0
        n = self.cls.shape[0]
        ok = (r >= 0) & (r < n) & (c >= 0) & (c < n)
        out = np.full(r.shape, UNSEEN, np.uint8)
        out[ok] = self.cls[r[ok], c[ok]]
        return out


class OracleLocalMap:
    """The town's true ground as the cameras would see it (module docstring). see: range m; drop: the share of the
    cells seen that are left out at random (to try the fusion with a patchier view); seed: for that."""

    kind = "oracle"

    def __init__(self, town, see=SEE_RANGE, drop=0.0, seed=0):
        self.R, self.truth = ground_raster(town)
        self.solid = self.truth == SOLID
        self.see, self.drop = float(see), float(drop)
        self.rng = np.random.default_rng(seed)
        n = int(math.ceil(see / GROUND_RES)) + 1
        dr, dc = np.mgrid[-n:n + 1, -n:n + 1]
        rng_m = np.hypot(dr, dc) * GROUND_RES
        keep = (rng_m <= see) & (rng_m >= BLIND_R)
        self._dr, self._dc, self._rm = dr[keep], dc[keep], rng_m[keep]
        self._ang = np.arctan2(-dr[keep], dc[keep])            # town-frame bearing of each cell (rows grow south)
        self._ray_a = np.arange(-FOV / 2, FOV / 2 + 1e-9, RAY_STEP)
        self._ray_r = np.arange(GROUND_RES / 2, see + GROUND_RES, GROUND_RES / 2)
        self.reset()

    def reset(self):
        self.seen_k = np.full(self.truth.shape, -10 ** 6, np.int32)   # the keyframe that last saw each cell
        self.k = 0
        self.key_pose = None

    def observe(self, pose):
        """The car at pose (x, y, yaw): take a keyframe if it has come KEY_STEP m or turned KEY_TURN since the last.
        True when it took one."""
        x, y, yaw = (float(v) for v in pose)
        if self.key_pose is not None:
            kx, ky, kyaw = self.key_pose
            turned = abs((yaw - kyaw + math.pi) % (2 * math.pi) - math.pi)
            if math.hypot(x - kx, y - ky) < KEY_STEP and turned < KEY_TURN:
                return False
        self.key_pose = (x, y, yaw)
        R = self.R
        cx, cy = R.to_px((x, y))
        r_car, c_car = int(math.floor(cy)), int(math.floor(cx))
        # how far each ray from the car gets before a building
        a = yaw + self._ray_a
        px = cx + np.cos(a)[:, None] * self._ray_r[None] / R.res
        py = cy - np.sin(a)[:, None] * self._ray_r[None] / R.res
        cc, rr = np.floor(px).astype(int), np.floor(py).astype(int)
        inside = (rr >= 0) & (rr < R.H) & (cc >= 0) & (cc < R.W)
        hit = np.zeros(rr.shape, bool)
        hit[inside] = self.solid[rr[inside], cc[inside]]
        first = np.where(hit.any(1), hit.argmax(1), len(self._ray_r))
        reach = np.append(self._ray_r, np.inf)[first] + GROUND_RES      # the building's face itself is seen
        # the cells in the front half, closer than their ray's reach
        rel = (self._ang - yaw + math.pi) % (2 * math.pi) - math.pi
        front = np.abs(rel) <= FOV / 2
        ray = np.clip(np.round((rel + FOV / 2) / RAY_STEP).astype(int), 0, len(self._ray_a) - 1)
        vis = front & (self._rm <= reach[ray])
        if self.drop > 0:
            vis &= self.rng.random(vis.shape) >= self.drop
        r, c = r_car + self._dr[vis], c_car + self._dc[vis]
        ok = (r >= 0) & (r < R.H) & (c >= 0) & (c < R.W)
        self.seen_k[r[ok], c[ok]] = self.k
        self.k += 1
        return True

    def grid(self, pose, half=HALF):
        """LocalGrid of the cells within `half` m of the car (each way, along the town's axes)."""
        R = self.R
        n = int(round(2 * half / R.res))
        cx, cy = R.to_px(pose[:2])
        r0, c0 = int(math.floor(cy)) - n // 2, int(math.floor(cx)) - n // 2
        cls = np.full((n, n), UNSEEN, np.uint8)
        rs, re = max(0, r0), min(R.H, r0 + n)
        cs, ce = max(0, c0), min(R.W, c0 + n)
        if rs < re and cs < ce:
            recent = self.seen_k[rs:re, cs:ce] > self.k - 1 - KEYS
            cls[rs - r0:re - r0, cs - c0:ce - c0] = np.where(recent, self.truth[rs:re, cs:ce], UNSEEN)
        return LocalGrid(cls, r0, c0, R)


def draw(grid: LocalGrid, scale=4):
    """A BGR picture of a LocalGrid (for looking at it): road grey, sidewalk light, other ground green, buildings
    brown, unseen black."""
    pal = np.array([[0, 0, 0], [110, 110, 110], [200, 200, 200], [80, 140, 90], [60, 90, 150]], np.uint8)
    img = pal[grid.cls]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
