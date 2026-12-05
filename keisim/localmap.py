"""What the car has seen of the ground around it, as a top-down grid (navigation P4, docs/learned_map.md 3).

    lm = OracleLocalMap(town)
    lm.observe(pose)                     # every step: a keyframe every KEY_STEP m / KEY_TURN of turning
    g = lm.grid(pose)                    # LocalGrid: classes (UNSEEN, ROAD, WALK, OTHER, SOLID) around the car

The grid is the town's own raster (ground_raster: GROUND_RES m cells, axis-aligned to the town's frame) cut around
the car, so that a map drawn into the same raster (keisim/fusion.py) lines up with it cell for cell. A cell holds what
was last seen there by one of the last KEYS keyframes, or UNSEEN. Cell (r, c) is centred on the raster's pixel
coordinates (c, r), as Raster.fill (cv2.fillPoly) puts polygons into it, not on (c + 0.5, r + 0.5): cell_of rounds.

OracleLocalMap sees the town's true ground (ground_raster: its roads, junctions, sidewalks and buildings, as
render/maptex.py draws them) where the cameras would: the front half (the rig's wide camera covers 180 degrees) out to
SEE_RANGE m, not the BLIND_R m around the car the cameras do not see, and not behind a building (rays cast over the
buildings' footprints). Other cars and people hide nothing from it.

CameraLocalMap (P4c) builds the same LocalGrid from what the rig's cameras see: every cell within SEE_RANGE m is
projected into each camera's image and takes the label of the four pixels around it where they agree on it and see the
ground (road and its markings, sidewalk, other ground: buildings, trees, cars and people in front of the cell hide it).
The labels come from views(pose) -> [View]: KeiSim's own renderer (true labels, on its flat ground: sim_views),
KeiView (true labels and depth: keiview_views) or a model's seg and depth of KeiView's images (model_views). With a
depth image, a ground pixel counts only if its depth puts it on the ground, and buildings are put in where their
depth puts them. A cell keeps what its finest view (the smallest footprint on the ground) saw. cut_far: a camera's
labels only up to some metres (by its depth).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import N_SEM, SEM
from .geometry import box_corners
from .render import rays as RY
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
# CameraLocalMap: the labels of the ground (SEM) as LocalGrid classes; any other label hides the ground behind it
GROUND_OF = np.full(N_SEM, UNSEEN, np.uint8)
GROUND_OF[[SEM["road"], SEM["marking"]]] = ROAD
GROUND_OF[SEM["sidewalk"]] = WALK
GROUND_OF[SEM["terrain"]] = OTHER
GROUND_Z = 0.5            # m: with a depth image, a ground pixel counts if its depth puts it this near the ground
SOLID_Z = 3.0             # m: ... and a building's pixel is put in (SOLID) if its depth puts it this low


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


def cell_of(R, pts):
    """(rows, cols) of Raster R's cells that hold town-frame points pts (module docstring: the nearest cell centre)."""
    px = R.to_px(pts)
    return np.floor(px[..., 1] + 0.5).astype(int), np.floor(px[..., 0] + 0.5).astype(int)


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
        return np.stack([R.x0 + (self.c0 + np.asarray(cols)) * R.res,
                         R.y1 - (self.r0 + np.asarray(rows)) * R.res], -1)

    def at(self, pts):
        """The classes at town-frame points (UNSEEN outside the grid)."""
        r, c = cell_of(self.raster, pts)
        r, c = r - self.r0, c - self.c0
        n = self.cls.shape[0]
        ok = (r >= 0) & (r < n) & (c >= 0) & (c < n)
        out = np.full(r.shape, UNSEEN, np.uint8)
        out[ok] = self.cls[r[ok], c[ok]]
        return out


class _Keyframes:
    """Keyframes (every KEY_STEP m or KEY_TURN of turning) and the cells the last KEYS of them saw (OracleLocalMap,
    CameraLocalMap). _cls: the classes the grid shows where a cell was seen."""

    def _new_keyframe(self, pose):
        x, y, yaw = (float(v) for v in pose)
        if self.key_pose is not None:
            kx, ky, kyaw = self.key_pose
            turned = abs((yaw - kyaw + math.pi) % (2 * math.pi) - math.pi)
            if math.hypot(x - kx, y - ky) < KEY_STEP and turned < KEY_TURN:
                return False
        self.key_pose = (x, y, yaw)
        return True

    def grid(self, pose, half=HALF):
        """LocalGrid of the cells within `half` m of the car (each way, along the town's axes)."""
        R = self.R
        n = int(round(2 * half / R.res))
        r_car, c_car = (int(v) for v in cell_of(R, pose[:2]))
        r0, c0 = r_car - n // 2, c_car - n // 2
        cls = np.full((n, n), UNSEEN, np.uint8)
        rs, re = max(0, r0), min(R.H, r0 + n)
        cs, ce = max(0, c0), min(R.W, c0 + n)
        if rs < re and cs < ce:
            recent = self.seen_k[rs:re, cs:ce] > self.k - 1 - KEYS
            cls[rs - r0:re - r0, cs - c0:ce - c0] = np.where(recent, self._cls[rs:re, cs:ce], UNSEEN)
        return LocalGrid(cls, r0, c0, R)


class OracleLocalMap(_Keyframes):
    """The town's true ground as the cameras would see it (module docstring). see: range m; drop: the share of the
    cells seen that are left out at random (to try the fusion with a patchier view); seed: for that."""

    kind = "oracle"

    def __init__(self, town, see=SEE_RANGE, drop=0.0, seed=0):
        self.R, self.truth = ground_raster(town)
        self._cls = self.truth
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
        if not self._new_keyframe(pose):
            return False
        x, y, yaw = self.key_pose
        R = self.R
        r_car, c_car = (int(v) for v in cell_of(R, (x, y)))
        # how far each ray from the car gets before a building
        a = yaw + self._ray_a
        rr, cc = cell_of(R, np.stack([x + np.cos(a)[:, None] * self._ray_r[None],
                                      y + np.sin(a)[:, None] * self._ray_r[None]], -1))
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


# ---------------------------------------------------------------------- from the cameras (P4c)
@dataclass
class View:
    """What one camera of the rig saw at a keyframe. seg: (h, w) labels (SEM) of the pixels (step i, step j) of its
    image (keipilot's half resolution: step 2); depth: (h, w) distances [m] from the camera centre (keisim/render/
    rays.py; 0: no surface), or None (the ground taken as flat). centres: where its pixels look through, "keiview"
    (rays.py: a pinhole's pixel u at u + 0.5) or "keisim" (KeiSim's own pinhole renderer: at u)."""
    cfg: object
    seg: np.ndarray
    depth: np.ndarray | None = None
    step: int = 2
    centres: str = "keiview"


class CameraLocalMap(_Keyframes):
    """The ground as the rig's cameras saw it (module docstring). views(pose) -> [View] of every camera with the car at
    pose, asked for at keyframes only."""

    kind = "camera"

    def __init__(self, town, views, see=SEE_RANGE):
        self.R, _ = ground_raster(town)
        self.views, self.see = views, float(see)
        n = int(math.ceil(see / GROUND_RES)) + 1
        dr, dc = np.mgrid[-n:n + 1, -n:n + 1]
        keep = np.hypot(dr, dc) * GROUND_RES <= see
        self._dr, self._dc = dr[keep], dc[keep]
        self._rays = {}
        self.reset()

    def reset(self):
        shape = (self.R.H, self.R.W)
        self.seen_k = np.full(shape, -10 ** 6, np.int32)
        self._cls = np.full(shape, UNSEEN, np.uint8)
        self.fine = np.full(shape, np.inf, np.float32)   # the footprint (m) of the view that gave each cell its class
        self.k = 0
        self.key_pose = None

    def _rays_of(self, v):
        key = (id(v.cfg), v.step)
        if key not in self._rays:                   # (the config kept with them: its id stays its own)
            self._rays[key] = (v.cfg, RY.camera_rays(v.cfg, v.step))
        return self._rays[key][1]

    def observe(self, pose):
        """As OracleLocalMap.observe; at a keyframe, the cells are filled from views(pose)."""
        if not self._new_keyframe(pose):
            return False
        x, y, yaw = self.key_pose
        R = self.R
        r_car, c_car = (int(v) for v in cell_of(R, (x, y)))
        r, c = r_car + self._dr, c_car + self._dc
        ok = (r >= 0) & (r < R.H) & (c >= 0) & (c < R.W)
        r, c = r[ok], c[ok]
        # where a cell is (module docstring), so that the cells line up with ground_raster's and the fusion's map
        pts = np.stack([R.x0 + c * R.res, R.y1 - r * R.res, np.zeros(len(r))], -1)
        cls = np.full(len(r), UNSEEN, np.uint8)
        fine = np.full(len(r), np.inf)
        solid = []
        for v in self.views((x, y, yaw)):
            C, Rm = RY.level_frame(v.cfg, x, y, yaw)
            uv, dist, inside = RY.project(v.cfg, pts, C, Rm)
            if v.centres == "keisim" and v.cfg.projection == "pinhole":
                uv = uv + 0.5
            h, w = v.seg.shape
            # the four pixels around where the cell falls: a class only where they agree (a pixel row of the wide
            # camera is ~5 m of ground 20 m ahead; between two rows the ground may be either)
            fu, fv = uv[:, 0] / v.step, uv[:, 1] / v.step
            j0, i0 = np.floor(fu).astype(int), np.floor(fv).astype(int)
            inside &= (i0 >= 0) & (i0 + 1 < h) & (j0 >= 0) & (j0 + 1 < w)
            i0, j0 = np.where(inside, i0, 0), np.where(inside, j0, 0)
            got = np.where(inside, GROUND_OF[v.seg[i0, j0]], UNSEEN)
            for di, dj in ((0, 1), (1, 0), (1, 1)):
                got = np.where(GROUND_OF[v.seg[i0 + di, j0 + dj]] == got, got, UNSEEN)
            if v.depth is not None:
                for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    d = v.depth[i0 + di, j0 + dj]
                    z = C[2] - d * self._rays_of(v)[i0 + di, j0 + dj, 1]      # the level frame's y is down
                    got = np.where((d > 0) & (np.abs(z) < GROUND_Z), got, UNSEEN)
                solid.append(self._solid(v, C, Rm))
            # a pixel's footprint on the ground grows with the distance squared (over the camera's height)
            fp = v.step * math.radians(v.cfg.fov_deg) / v.cfg.width * dist ** 2 / max(C[2], 0.1)
            put = (got != UNSEEN) & (fp < fine)
            cls[put], fine[put] = got[put], fp[put]
        put = cls != UNSEEN
        r, c, cls, fine = r[put], c[put], cls[put], fine[put]
        if solid:                                           # buildings, where no view saw the ground
            sr, sc, sf = (np.concatenate(a) for a in zip(*solid))
            new = ~np.isin(sr * R.W + sc, r * R.W + c)
            r, c = np.append(r, sr[new]), np.append(c, sc[new])
            cls, fine = np.append(cls, np.full(int(new.sum()), SOLID, np.uint8)), np.append(fine, sf[new])
        old = self.seen_k[r, c] <= self.k - 1 - KEYS
        better = old | (fine <= self.fine[r, c])
        self._cls[r[better], c[better]] = cls[better]
        self.fine[r[better], c[better]] = fine[better]
        self.seen_k[r, c] = self.k
        self.k += 1
        return True

    def _solid(self, v, C, Rm):
        """(rows, cols, footprints) of the cells where view v's depth puts the building pixels it has low enough."""
        R = self.R
        b = (v.seg == SEM["building"]) & (v.depth > 0)
        if not b.any():
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
        P = RY.unproject(v.depth[b], self._rays_of(v)[b], C, Rm)
        hor = np.hypot(P[:, 0] - C[0], P[:, 1] - C[1])
        k = (P[:, 2] < SOLID_Z) & (hor <= self.see)
        rr, cc = cell_of(R, P[k, :2])
        ok = (rr >= 0) & (rr < R.H) & (cc >= 0) & (cc < R.W)
        fp = v.step * math.radians(v.cfg.fov_deg) / v.cfg.width * hor[k] ** 2 / max(C[2], 0.1)
        return rr[ok], cc[ok], fp[ok]


# ---------------------------------------------------------------------- the views
def empty_scene(town):
    """A SceneState with no cars, people or bicycles (the static town only), for drawing views without traffic."""
    from .render.camera import SceneState
    z2, z0 = np.zeros((0, 2)), np.zeros(0)
    return SceneState(z2, z0, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, bool),
                      z2, z0, z0, np.zeros((0, 3, 3)), z0, np.zeros(len(town.signal_heads), int))


def half_res(img):
    """keipilot's half resolution of a full image (keipilot/data.py ShardWriter._seg): every other pixel of every
    other row."""
    return img[::2, ::2]


def sim_views(renderers, scene, weather=None):
    """views(pose) of KeiSim's own renderers (keisim/render/rig.py make_renderer, a rig's cameras): their true labels
    at half resolution, no depth (KeiSim's ground is flat). scene, weather: a SceneState and a weather, or callables
    giving the current ones."""
    if weather is None:
        from .render.camera import make_weather
        weather = make_weather("noon", np.random.default_rng(0))

    def views(pose):
        st = scene() if callable(scene) else scene
        w = weather() if callable(weather) else weather
        return [View(cam.cfg, half_res(cam.render(pose, st, w, want_rgb=False, want_seg=True)[1]), None, 2,
                     "keisim") for cam in renderers]
    return views


def keiview_views(kv, cameras, scene, t=0.0):
    """views(pose) of KeiView (KeiViewRenderer kv with the town loaded, drawing `cameras`): its true labels and depth at
    half resolution. scene, t: a SceneState and the time, or callables giving the current ones."""
    def views(pose):
        st = scene() if callable(scene) else scene
        tt = t() if callable(t) else t
        imgs, deps = kv.render_rig_depth(pose, st, tt, want_rgb=False, want_seg=True)
        return [View(cfg, half_res(seg), RY.decode_depth(half_res(dep)), 2)
                for cfg, (_, seg), dep in zip(cameras, imgs, deps)]
    return views


def model_views(ground, cameras, images):
    """views(pose) of a model's seg and depth (keipilot.agent.KeiPilotAgent.ground) of the images the rig's cameras
    took: images(pose) -> [BGR image] of every camera; ground([BGR]) -> [(labels, depth m)] at half resolution."""
    def views(pose):
        return [View(cfg, seg, dep, 2) for cfg, (seg, dep) in zip(cameras, ground(images(pose)))]
    return views


def cut_far(views, see):
    """views(pose) with what camera name -> m `see` saw farther than that (by its depth) taken as sky: neither ground
    nor buildings there (e.g. {"wide": 20.0}: a model's far ground from the wide camera, a pixel row of which is
    metres of ground, is poor; docs/learned_map.md 4.1). Views without depth are left as they are."""
    def cut(pose):
        out = []
        for v in views(pose):
            m = see.get(v.cfg.name)
            if m is not None and v.depth is not None:
                seg = v.seg.copy()
                seg[v.depth > m] = SEM["sky"]
                v = View(v.cfg, seg, v.depth, v.step, v.centres)
            out.append(v)
        return out
    return cut


def draw(grid: LocalGrid, scale=4):
    """A BGR picture of a LocalGrid (for looking at it): road grey, sidewalk light, other ground green, buildings
    brown, unseen black."""
    pal = np.array([[0, 0, 0], [110, 110, 110], [200, 200, 200], [80, 140, 90], [60, 90, 150]], np.uint8)
    img = pal[grid.cls]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
