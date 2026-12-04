"""Camera pixels first: the chase view from the driving cameras' own colours, kept over the distance driven.

The displays so far draw a regressed image and blend observed colours into it softly, from at most three ticks.
Here the order is the other way round. Every tick's colours (read from the frozen stem), estimated depth and
static mask are kept as a key frame once the car has moved `step` metres. A view is drawn by warping the current
tick first and then ever older key frames into it (a z-buffer of the estimated depth, then a colour lookup at the
cameras' full resolution), and only what no camera ever saw is left to the display underneath.

Everything used here exists at run time: the stem colours, the depth head, the driving model's own segmentation and
the odometry. No teacher, no true depth, no training.
"""
from collections import deque
import math

import numpy as np
import torch
from torch.nn import functional as F

from keisim.config import CAMERA_RIGS, SEM
from keisim.render import rays
from .spatial import camera_grid, ray_points

CAMS = CAMERA_RIGS["wide_narrow"]
MOVING = (SEM["vehicle"], SEM["pedestrian"])
ROAD = (SEM["road"], SEM["marking"])
GROUND = (SEM["road"], SEM["marking"], SEM["sidewalk"], SEM["terrain"])


def median3(depth):
    """3x3 median of a depth map (n, h, w) over the cells that have a surface; cells without one stay empty."""
    x = torch.where(depth > 0, depth, torch.full_like(depth, torch.inf))
    patches = F.unfold(F.pad(x[:, None], (1, 1, 1, 1), mode="replicate"), 3)                 # (n, 9, h*w)
    count = torch.isfinite(patches).sum(1)
    ordered = patches.sort(1).values
    middle = ordered.gather(1, ((count - 1) // 2).clamp_min(0)[:, None])[:, 0]
    return torch.where(depth > 0, middle.reshape(depth.shape), depth)


def _to_frame(points, pose_from, pose_to):
    """Ego-frame points (..., 3) of the car at pose_from (x, y, yaw in the odometry frame) in the car's frame at pose_to."""
    c, s = math.cos(pose_from[2]), math.sin(pose_from[2])
    x, y, z = points.unbind(-1)
    wx, wy = c * x - s * y + pose_from[0] - pose_to[0], s * x + c * y + pose_from[1] - pose_to[1]
    c, s = math.cos(pose_to[2]), math.sin(pose_to[2])
    return torch.stack((c * wx + s * wy, -s * wx + c * wy, z), -1)


class KeyFrame:
    __slots__ = ("colors", "depth", "static", "road", "ground", "pose", "time")

    def __init__(self, colors, depth, static, road, ground, pose, time):
        self.colors, self.depth, self.static, self.road, self.ground = colors, depth, static, road, ground
        self.pose, self.time = pose, time


class PixelMemory:
    """step: metres between key frames. keys: how many are kept. recent: the last ticks, always kept (the car may
    stand). tolerance: (relative, metres) of the depth agreement that accepts a colour. policy, closer: see render().
    plane: read the level road by its plane instead of the depth cells. despeckle: drop lone splats.
    safe_px: a colour is used only where the depth head's usual error (errors: relative, on the ground and on
    everything else) moves it by at most this many pixels of a 256 wide view (0: no such test). smooth: 3x3 median
    of the depth."""
    def __init__(self, device, *, step=1.0, keys=40, recent=2, tolerance=(.10, .3), moving_p=.15, policy="sticky",
                 closer=1.5, plane=True, despeckle=True, safe_px=0., smooth=False, errors=(.02, .11)):
        self.step, self.recent_n, self.tolerance, self.moving_p = step, recent, tolerance, moving_p
        self.policy, self.closer, self.plane, self.despeckle = policy, closer, plane, despeckle
        self.safe_px, self.smooth, self.errors = safe_px, smooth, errors
        self.keys = deque(maxlen=keys)
        self.recent = deque(maxlen=recent)
        origins, directions = [], []
        for cam in CAMS:
            center, rotation = rays.level_frame(cam, 0., 0., 0.)
            origins.append(center)
            directions.append(rays.camera_rays(cam) @ rotation)                 # every pixel's line of sight
        self.origins = torch.tensor(np.stack(origins), dtype=torch.float32, device=device)
        self.directions = torch.tensor(np.stack(directions), dtype=torch.float32, device=device)
        self.pose = np.zeros(3)
        self.current = None
        self.episode = self.time = None
        self.used = 0

    def reset(self):
        self.keys.clear()
        self.recent.clear()
        self.pose[:] = 0
        self.current = None

    @torch.inference_mode()
    def observe(self, colors, depth, logits, episode, t, delta):
        """colors (1, 2, 3, 160, 320) in 0..1, depth (1, 2, 80, 160) metres (0: no surface), logits: the driving
        model's segmentation of both cameras (1, 2, classes, h, w), delta: (dx, dy, dyaw) since the last tick."""
        if self.episode != episode or self.time is None or not math.isclose(t - self.time, .1, abs_tol=1e-6):
            self.reset()
        else:
            dx, dy, yaw = (float(v) for v in delta)
            c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
            self.pose += (c * dx - s * dy, s * dx + c * dy, yaw)
        self.episode, self.time = episode, t
        if self.current is not None:
            last = self.keys[-1].pose if self.keys else None
            moved = last is None or math.hypot(*(self.current.pose[:2] - last[:2])) >= self.step \
                or abs(math.remainder(self.current.pose[2] - last[2], math.tau)) >= math.radians(10)
            if moved:
                self.keys.append(self.current)
            else:
                self.recent.append(self.current)
        probs = logits[0].float().softmax(1)
        moving = F.interpolate(probs[:, list(MOVING)].sum(1, keepdim=True), size=depth.shape[-2:], mode="bilinear", align_corners=False)
        static = F.max_pool2d(moving, 5, 1, 2)[:, 0] < self.moving_p
        road = F.interpolate(probs[:, list(ROAD)].sum(1, keepdim=True), size=depth.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        ground = F.interpolate(probs[:, list(GROUND)].sum(1, keepdim=True), size=depth.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        d = depth[0].float()
        if self.smooth:
            d = median3(d)
        self.current = KeyFrame(colors[0].float(), d, static, road, ground, self.pose.copy(), t)

    def _lookup(self, frame, points, static_only, road_only=False):
        """Colours of points (N, 3) in the frame's own ego frame, where one of its cameras saw that surface:
        (colour (N, 3), found (N,), distance from the camera (N,), static (N,), ground (N,))."""
        n = len(points)
        pts = points[None, None]
        found = torch.zeros(n, dtype=torch.bool, device=points.device)
        color = torch.zeros(n, 3, device=points.device)
        source = torch.zeros(n, device=points.device)
        still = torch.zeros(n, dtype=torch.bool, device=points.device)
        flat = torch.zeros(n, dtype=torch.bool, device=points.device)
        for k in (1, 0):                                                         # the narrow camera's pixels are denser
            cam = CAMS[k]
            grid, inside = camera_grid(pts, cam, 1)
            half, _ = camera_grid(pts, cam, 2)
            near = F.grid_sample(frame.depth[None, k:k+1], half, mode="nearest", padding_mode="border", align_corners=False)[0, 0, 0]
            expected = (points - self.origins[k]).norm(dim=-1)
            good = inside[0, 0] & (near > 0) & ((near - expected).abs() <= self.tolerance[0] * expected + self.tolerance[1])
            static = F.grid_sample(frame.static[None, k:k+1].float(), half, mode="nearest", padding_mode="border",
                                   align_corners=False)[0, 0, 0] > .5
            if static_only:
                good &= static
            if road_only:
                good &= F.grid_sample(frame.road[None, k:k+1], half, mode="bilinear", padding_mode="border",
                                      align_corners=False)[0, 0, 0] > .6
            good &= ~found
            if good.any():
                sampled = F.grid_sample(frame.colors[None, k], grid, mode="bilinear", padding_mode="border", align_corners=False)
                color[good] = sampled[0, :, 0].T[good]
                source[good] = expected[good]
                still[good] = static[good]
                flat[good] = (F.grid_sample(frame.ground[None, k:k+1], half, mode="nearest", padding_mode="border",
                                            align_corners=False)[0, 0, 0] > .5)[good]
                found |= good
        return color, found, source, still, flat

    def _candidate(self, frame, view, dirs, target_pose, static_only, radius, plane):
        """What `frame` shows of the view: (rgb (h, w, 3), found (h, w), camera distance (h, w), static (h, w),
        any splat (h, w))."""
        h, w = dirs.shape[:2]
        device = dirs.device
        center, forward, up = view[0, 0:3], view[0, 3:6], view[0, 6:9]
        right = torch.linalg.cross(forward, up, dim=0)
        slope = math.tan(math.radians(float(view[0, 9])) / 2)
        aspect = float(view[0, 10])
        z = torch.full((h * w,), torch.inf, device=device)
        full = frame.depth.repeat_interleave(2, 1).repeat_interleave(2, 2)       # depth cell (i, j) is pixel (2i, 2j)
        keep = full > 0
        if static_only:
            keep &= frame.static.repeat_interleave(2, 1).repeat_interleave(2, 2)
        for k in range(2):
            m = keep[k]
            if not m.any():
                continue
            pts = self.origins[k] + full[k][m][:, None] * self.directions[k][m]
            pts = _to_frame(pts, frame.pose, target_pose) - center
            depth = pts @ forward
            u = ((pts @ right) / (depth.clamp_min(.01) * slope * aspect) + 1) * w / 2 - .5
            v = (1 - (pts @ up) / (depth.clamp_min(.01) * slope)) * h / 2 - .5
            x0, y0, r = torch.round(u).long(), torch.round(v).long(), pts.norm(dim=-1)
            front = depth > .05
            for dy in range(-radius[k], radius[k] + 1):
                for dx in range(-radius[k], radius[k] + 1):
                    x, y = x0 + dx, y0 + dy
                    ok = front & (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    z.scatter_reduce_(0, (y * w + x)[ok], r[ok], reduce="amin")
        z = z.reshape(h, w)
        rgb = torch.zeros(h, w, 3, device=device)
        found = torch.zeros(h, w, dtype=torch.bool, device=device)
        source = torch.zeros(h, w, device=device)
        still = torch.zeros(h, w, dtype=torch.bool, device=device)
        splat = torch.isfinite(z)
        if plane:
            # the road is level: where the line of sight meets it and nothing was splatted in front, read the road
            # the frame saw there (no rounding to depth cells, so lane markings keep their edges)
            reach = (-center[2] / dirs[..., 2].clamp(max=-1e-4)).clamp(max=200.)
            want = (dirs[..., 2] < -.02) & (reach < 90.) & ~(z < .9 * reach - .3)
            if want.any():
                points = _to_frame(center + dirs[want] * reach[want][:, None], target_pose, frame.pose)
                color, ok, src, st, _ = self._lookup(frame, points, static_only, road_only=True)
                index = want.nonzero(as_tuple=False)[ok]
                rgb[index[:, 0], index[:, 1]] = color[ok]
                source[index[:, 0], index[:, 1]] = src[ok]
                still[index[:, 0], index[:, 1]] = st[ok]
                found[index[:, 0], index[:, 1]] = True
        want = splat & ~found
        if want.any():
            target = center + dirs[want] * z[want][:, None]
            points = _to_frame(target, target_pose, frame.pose)
            color, ok, src, st, flat = self._lookup(frame, points, static_only)
            if self.safe_px > 0:
                # where would the pixel land if the camera's depth were 10 % longer?
                eye = _to_frame(self.origins[0][None], frame.pose, target_pose)[0]
                far = (eye + 1.1 * (target - eye)) - center
                near = target - center

                def pixel(q):
                    d = (q @ forward).clamp_min(.01)
                    return torch.stack((((q @ right) / (d * slope * aspect)) * w / 2, -((q @ up) / (d * slope)) * h / 2), -1)
                shift = (pixel(far) - pixel(near)).norm(dim=-1) * (256 / w)
                usual = torch.where(flat, self.errors[0], self.errors[1]) / .10
                ok &= shift * usual <= self.safe_px
            index = want.nonzero(as_tuple=False)[ok]
            rgb[index[:, 0], index[:, 1]] = color[ok]
            source[index[:, 0], index[:, 1]] = src[ok]
            still[index[:, 0], index[:, 1]] = st[ok]
            found[index[:, 0], index[:, 1]] = True
        return rgb, found, source, still, splat

    def _sky(self, frame, view, dirs, rgb, covered, blocked):
        """Where the current cameras see no surface along the same direction, the view shows their sky."""
        want = ~covered & ~blocked & (dirs[..., 2] > -.02)
        if not want.any():
            return
        points = (view[0, 0:3] + 5000. * dirs[want])[None, None]
        done = torch.zeros(points.shape[2], dtype=torch.bool, device=rgb.device)
        color = torch.zeros(points.shape[2], 3, device=rgb.device)
        for k in (1, 0):
            grid, inside = camera_grid(points, CAMS[k], 1)
            half, _ = camera_grid(points, CAMS[k], 2)
            near = F.grid_sample(frame.depth[None, k:k+1], half, mode="nearest", padding_mode="border", align_corners=False)[0, 0, 0]
            good = inside[0, 0] & (near == 0) & ~done
            if good.any():
                sampled = F.grid_sample(frame.colors[None, k], grid, mode="bilinear", padding_mode="border", align_corners=False)
                color[good] = sampled[0, :, 0].T[good]
                done |= good
        index = want.nonzero(as_tuple=False)[done]
        rgb[index[:, 0], index[:, 1]] = color[done]
        covered[index[:, 0], index[:, 1]] = True

    @torch.inference_mode()
    def render(self, view, size, *, history_allowed=None, full=.995):
        """view (1, 11), size (h, w). history_allowed (h, w) bool: where older frames may fill (None: everywhere).
        Returns (rgb (1, 3, h, w), covered (1, 1, h, w) bool, from_now (1, 1, h, w) bool).

        policy "newest": the current tick, then ever older frames fill what is still empty.
        policy "sticky": a static surface keeps the frame that drew it until a frame saw it from `closer` times
        nearer (so its colours and its depth error stay put on the surface instead of changing with every tick);
        moving things always come from the current tick."""
        if self.current is None:
            raise ValueError("observe a driving tick first")
        h, w = size
        device = self.current.depth.device
        dirs = ray_points(view, h, w, (1.,))[0, 1] - view[0, :3]                # (h, w, 3) unit lines of sight
        scale = w / 256
        radius = (max(1, math.ceil(scale)), max(0, math.ceil(scale) - 1))
        pose = self.current.pose
        allow = torch.ones(h, w, dtype=torch.bool, device=device) if history_allowed is None else history_allowed
        now_rgb, now_found, now_src, now_static, now_splat = self._candidate(self.current, view, dirs, pose, False, radius, self.plane)
        older = sorted((f for f in (*self.recent, *self.keys) if f.time < self.current.time), key=lambda f: f.time, reverse=True)
        self.used = 0
        if self.policy == "newest":
            rgb, covered = now_rgb, now_found.clone()
            self._sky(self.current, view, dirs, rgb, covered, now_splat)
            for frame in older:
                if covered.float().mean() >= full:
                    break
                c, ok, _, _, _ = self._candidate(frame, view, dirs, pose, True, radius, self.plane)
                take = ok & ~covered & allow
                rgb[take] = c[take]
                covered |= take
                self.used += 1
        else:
            rgb = torch.zeros(h, w, 3, device=device)
            covered = torch.zeros(h, w, dtype=torch.bool, device=device)
            sky = torch.zeros_like(rgb)
            sky_ok = torch.zeros_like(covered)
            self._sky(self.current, view, dirs, sky, sky_ok, now_splat)
            allow = allow & ~sky_ok
            held = torch.full((h, w), torch.inf, device=device)                  # camera distance of the frame that holds a pixel
            for frame in reversed(older):                                        # oldest first, as a running memory would see them
                c, ok, src, _, _ = self._candidate(frame, view, dirs, pose, True, radius, self.plane)
                take = ok & allow & (src * self.closer < held)
                rgb[take], held[take] = c[take], src[take]
                covered |= take
                self.used += 1
            static_now = now_found & now_static & (now_src * self.closer < held)
            moving_now = now_found & ~now_static
            take = static_now | moving_now
            rgb[take] = now_rgb[take]
            covered |= take
            sky_ok &= ~covered
            rgb[sky_ok] = sky[sky_ok]
            covered |= sky_ok
            now_found = take
        if self.despeckle:
            # a lone covered pixel among empty ones is a stray splat
            near = F.avg_pool2d(covered[None, None].float(), 3, 1, 1)[0, 0] * 9 - covered.float()
            covered &= near >= 2
        return rgb.permute(2, 0, 1)[None], covered[None, None], (now_found & covered)[None, None]


def remember_reference(reference):
    """Let a TemporalDisplay draw each view once a tick. Its picture depends only on the observation and the view,
    and the base display, the memory's guard and the background repair all ask for the same one."""
    if getattr(reference, "remembered", None) is not None:
        return reference
    observe, render = reference.observe, reference.render
    kept = {}

    def observed(*args):
        kept.clear()
        return observe(*args)

    def rendered(view, *, return_reference=False):
        entry = kept.get(id(view))
        if entry is None or entry[0] is not view:                   # the tensor itself, kept so its id stays its own
            entry = kept[id(view)] = (view, render(view, return_reference=True))
        return entry[1] if return_reference else entry[1][:3]
    reference.observe, reference.render, reference.remembered = observed, rendered, kept
    return reference


class PixelMemoryDrive:
    """The camera-pixel layer over another display (`base`, e.g. RefinedDrive): observe a tick once, render any view.
    It can stand where the base stood (under ResolutionDrive, the 384 head).

    guard: older frames do not fill where the base renderer's own semantics of the view show a car or a pedestrian
    (their unseen sides would otherwise be painted with the road that was there before).
    kind: the memory's class (PixelMemory, or one of the faster ones below); share: remember_reference."""
    def __init__(self, base, detail, device, *, guard=True, guard_p=.25, kind=None, share=False, **memory):
        self.base, self.detail, self.guard, self.guard_p = base, detail.eval(), guard, guard_p
        self.memory = (kind or PixelMemory)(device, **memory)
        self.cover = None
        if share:
            remember_reference(self._reference())

    @property
    def control(self):
        return self.base.control

    def warm(self, view, size=(128, 256)):
        if hasattr(self.memory, "warm"):
            self.memory.warm(view, size)

    def _reference(self):
        return self.base.control.reference if hasattr(self.base, "control") else self.base.reference

    @torch.inference_mode()
    def observe(self, features, episode, t, delta):
        self.base.observe(features, episode, t, delta)
        encoded = getattr(getattr(self.base, "control", None), "encoded", None)
        colors = encoded[0] if encoded is not None else self.detail.encode(features["stem"], features["source_logits"])[0]
        self.memory.observe(colors, features["estimated_depth"], features["source_logits"], episode, t, delta)

    def _objects(self, view, size):
        semantic = self._reference().render(view)[1].float().softmax(1)
        objects = semantic[:, list(MOVING)].sum(1, keepdim=True)
        objects = F.interpolate(objects, size=size, mode="bilinear", align_corners=False)
        return F.max_pool2d(objects, 5, 1, 2)[0, 0] > self.guard_p

    @torch.inference_mode()
    def render(self, view, slot=0, *, parts=False):
        under = self.base.render(view, slot)
        size = under.shape[-2:]
        allowed = ~self._objects(view, size) if self.guard else None
        rgb, covered, now = self.memory.render(view, size, history_allowed=allowed)
        self.cover = covered
        out = torch.where(covered, rgb, under.float())
        return (out, under, covered, now) if parts else out


# ------------------------------------------------------------------------------------------------- the same, fast

def _grids(points, cam):
    """camera_grid(points, cam, 1), camera_grid(points, cam, 2) and their validity in one pass."""
    x, y, z = points.unbind(-1)
    forward, right, down = x - cam.x, cam.y - y, cam.z - z
    pitch = math.radians(cam.pitch_deg)
    if cam.projection == "cylindrical":
        f = cam.width / math.radians(cam.fov_deg)
        horizontal = torch.hypot(forward, right)
        u = cam.width / 2 + f * torch.atan2(right, forward)
        v = cam.height / 2 - f * math.tan(pitch) + f * down / horizontal.clamp_min(1e-5)
        valid = horizontal > 1e-5
    else:
        f = (cam.width / 2) / math.tan(math.radians(cam.fov_deg) / 2)
        depth = down * math.sin(pitch) + forward * math.cos(pitch)
        u = cam.width / 2 - .5 + f * right / depth.clamp_min(1e-5)
        v = cam.height / 2 - .5 + f * (down * math.cos(pitch) - forward * math.sin(pitch)) / depth.clamp_min(1e-5)
        valid = depth > 1e-5
    valid = valid & (u > -.5) & (u < cam.width - .5) & (v > -.5) & (v < cam.height - .5)
    outside = ~valid[..., None]
    u2, v2 = 2 * u, 2 * v
    grid = torch.stack(((u2 + 1) / cam.width - 1, (v2 + 1) / cam.height - 1), -1).masked_fill(outside, 2)
    half = torch.stack(((u2 + 2) / cam.width - 1, (v2 + 2) / cam.height - 1), -1).masked_fill(outside, 2)
    return grid, half, valid


class _Kept:
    __slots__ = ("slot", "pose", "time")

    def __init__(self, slot, pose, time):
        self.slot, self.pose, self.time = slot, pose, time


class PixelMemoryFast(PixelMemory):
    """The picture of PixelMemory (sticky policy) with every kept frame handled in one batch.

    PixelMemory walks the kept frames one by one, about a thousand small GPU calls each. Here the frames live in
    fixed buffers; one scatter per camera splats all of them into a stack of z-buffers (the splat radius becomes a
    min-pool of a padded buffer, which gives the same z-buffer), the colour lookups run once over the stack, and
    only the sticky hand-over between frames stays a loop over frames (three calls each)."""
    def __init__(self, device, **options):
        super().__init__(device, **options)
        if self.policy != "sticky":
            raise ValueError("PixelMemoryFast draws the sticky policy only")
        self.device = device
        self.slots = self.keys.maxlen + self.recent_n + 2
        self.free = list(range(self.slots))
        self.colors = self.maps = self.points = self.keep_all = self.keep_static = None

    def reset(self):
        super().reset()
        self.free = list(range(self.slots))

    def _push(self, queue, frame):
        if len(queue) == queue.maxlen:
            self.free.append(queue[0].slot)
        queue.append(frame)

    @torch.inference_mode()
    def observe(self, colors, depth, logits, episode, t, delta):
        if self.episode != episode or self.time is None or not math.isclose(t - self.time, .1, abs_tol=1e-6):
            self.reset()
        else:
            dx, dy, yaw = (float(v) for v in delta)
            c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
            self.pose += (c * dx - s * dy, s * dx + c * dy, yaw)
        self.episode, self.time = episode, t
        if self.current is not None:
            last = self.keys[-1].pose if self.keys else None
            moved = last is None or math.hypot(*(self.current.pose[:2] - last[:2])) >= self.step \
                or abs(math.remainder(self.current.pose[2] - last[2], math.tau)) >= math.radians(10)
            self._push(self.keys if moved else self.recent, self.current)
        probs = logits[0].float().softmax(1)
        size = depth.shape[-2:]
        moving = F.interpolate(probs[:, list(MOVING)].sum(1, keepdim=True), size=size, mode="bilinear", align_corners=False)
        static = F.max_pool2d(moving, 5, 1, 2)[:, 0] < self.moving_p
        road = F.interpolate(probs[:, list(ROAD)].sum(1, keepdim=True), size=size, mode="bilinear", align_corners=False)[:, 0]
        ground = F.interpolate(probs[:, list(GROUND)].sum(1, keepdim=True), size=size, mode="bilinear", align_corners=False)[:, 0]
        d = depth[0].float()
        if self.smooth:
            d = median3(d)
        if self.colors is None:
            n, dev = self.slots, self.device
            self.colors = [torch.zeros(n, *colors.shape[2:], device=dev) for _ in range(2)]          # (n, 3, 160, 320)
            self.maps = [torch.zeros(n, 4, *size, device=dev) for _ in range(2)]                    # depth, static, ground, road
            self.points = torch.zeros(n, 2, *self.directions.shape[1:], device=dev)                 # (n, 2, 160, 320, 3)
            self.keep_all = torch.zeros(n, 2, *self.directions.shape[1:3], dtype=torch.bool, device=dev)
            self.keep_static = torch.zeros_like(self.keep_all)
        slot = self.free.pop()
        full = d.repeat_interleave(2, 1).repeat_interleave(2, 2)                 # depth cell (i, j) is pixel (2i, 2j)
        for k in range(2):
            self.colors[k][slot] = colors[0, k].float()
            self.maps[k][slot] = torch.stack((d[k], static[k].float(), ground[k], road[k]))
            self.points[slot, k] = self.origins[k] + full[k][..., None] * self.directions[k]
        self.keep_all[slot] = full > 0
        self.keep_static[slot] = self.keep_all[slot] & static.repeat_interleave(2, 1).repeat_interleave(2, 2)
        self.current = _Kept(slot, self.pose.copy(), t)

    def _lookup_all(self, colors, maps, points, static_only, road_only):
        """_lookup for a stack of frames: points (f, h, w, 3) in each frame's own ego frame, static_only (f, 1, 1)."""
        shape = points.shape[:3]
        dev = points.device
        found = torch.zeros(shape, dtype=torch.bool, device=dev)
        color = torch.zeros(shape[0], 3, *shape[1:], device=dev)
        source = torch.zeros(shape, device=dev)
        still = torch.zeros_like(found)
        flat = torch.zeros_like(found)
        for k in (1, 0):                                                         # the narrow camera's pixels are denser
            grid, half, inside = _grids(points, CAMS[k])
            cells = F.grid_sample(maps[k][:, :3], half, mode="nearest", padding_mode="border", align_corners=False)
            near, static = cells[:, 0], cells[:, 1] > .5
            expected = (points - self.origins[k]).norm(dim=-1)
            good = inside & (near > 0) & ((near - expected).abs() <= self.tolerance[0] * expected + self.tolerance[1])
            good &= static | ~static_only
            if road_only:
                good &= F.grid_sample(maps[k][:, 3:4], half, mode="bilinear", padding_mode="border", align_corners=False)[:, 0] > .6
            good &= ~found
            sampled = F.grid_sample(colors[k], grid, mode="bilinear", padding_mode="border", align_corners=False)
            color = torch.where(good[:, None], sampled, color)
            source = torch.where(good, expected, source)
            still = torch.where(good, static, still)
            flat = torch.where(good, cells[:, 2] > .5, flat)
            found |= good
        return color, found, source, still, flat

    @torch.inference_mode()
    def render(self, view, size, *, history_allowed=None, full=.995):
        if self.current is None:
            raise ValueError("observe a driving tick first")
        h, w = size
        dev = self.device
        dirs = ray_points(view, h, w, (1.,))[0, 1] - view[0, :3]                # (h, w, 3) unit lines of sight
        scale = w / 256
        radius = (max(1, math.ceil(scale)), max(0, math.ceil(scale) - 1))
        pose = self.current.pose
        allow = torch.ones(h, w, dtype=torch.bool, device=dev) if history_allowed is None else history_allowed
        frames = sorted((f for f in (*self.recent, *self.keys) if f.time < self.current.time), key=lambda f: f.time)
        frames.append(self.current)                                              # oldest first, the current tick last
        n = len(frames)
        self.used = n - 1
        index = torch.tensor([f.slot for f in frames], device=dev)
        poses = np.stack([f.pose for f in frames])
        cf, sf, fx, fy = (torch.tensor(v, dtype=torch.float32, device=dev) for v in
                          (np.cos(poses[:, 2]), np.sin(poses[:, 2]), poses[:, 0], poses[:, 1]))
        ct, st = math.cos(pose[2]), math.sin(pose[2])
        static_only = torch.ones(n, dtype=torch.bool, device=dev)
        static_only[-1] = False                                                  # moving things come from the current tick
        center, forward, up = view[0, 0:3], view[0, 3:6], view[0, 6:9]
        right = torch.linalg.cross(forward, up, dim=0)
        slope = math.tan(math.radians(float(view[0, 9])) / 2)
        aspect = float(view[0, 10])

        # every frame's depth points in the view, one z-buffer a frame
        x, y, zz = self.points[index].unbind(-1)                                 # (n, 2, 160, 320)
        a, b, c, d = (v.view(n, 1, 1, 1) for v in (cf, sf, fx, fy))
        wx, wy = a * x - b * y + c - pose[0], b * x + a * y + d - pose[1]
        pts = torch.stack((ct * wx + st * wy, -st * wx + ct * wy, zz), -1) - center
        depth = pts @ forward
        u = ((pts @ right) / (depth.clamp_min(.01) * slope * aspect) + 1) * w / 2 - .5
        v = (1 - (pts @ up) / (depth.clamp_min(.01) * slope)) * h / 2 - .5
        x0, y0, r = torch.round(u).long(), torch.round(v).long(), pts.norm(dim=-1)
        keep = torch.where(static_only.view(n, 1, 1, 1), self.keep_static[index], self.keep_all[index]) & (depth > .05)
        z = torch.full((n, h, w), torch.inf, device=dev)
        for k in range(2):
            pad = radius[k]
            hp, wp = h + 2 * pad, w + 2 * pad
            xk, yk = x0[:, k] + pad, y0[:, k] + pad
            ok = keep[:, k] & (xk >= 0) & (xk < wp) & (yk >= 0) & (yk < hp)
            cell = torch.arange(n, device=dev).view(n, 1, 1) * (hp * wp) + yk * wp + xk
            cell = torch.where(ok, cell, n * hp * wp)                             # the rest lands in a spare cell
            buffer = torch.full((n * hp * wp + 1,), torch.inf, device=dev)
            buffer.scatter_reduce_(0, cell.reshape(-1), r[:, k].reshape(-1), reduce="amin")
            buffer = buffer[:-1].view(n, 1, hp, wp)
            if pad:                                                              # a splat of this radius
                buffer = -F.max_pool2d(-buffer, 2 * pad + 1, 1)
            z = torch.minimum(z, buffer[:, 0])
        splat = torch.isfinite(z)

        a, b, c, d = (v.view(n, 1, 1) for v in (cf, sf, fx, fy))

        def to_frames(points):
            """Points of the view's ego frame, (h, w, 3) or (n, h, w, 3), in every frame's own ego frame."""
            px, py, pz = points.unbind(-1)
            qx, qy = ct * px - st * py + pose[0] - c, st * px + ct * py + pose[1] - d
            return torch.stack((a * qx + b * qy, -b * qx + a * qy, pz.expand_as(qx)), -1)

        colors = [buffer[index] for buffer in self.colors]
        maps = [buffer[index] for buffer in self.maps]
        only = static_only.view(n, 1, 1)
        found = torch.zeros(n, h, w, dtype=torch.bool, device=dev)
        rgb = torch.zeros(n, 3, h, w, device=dev)
        source = torch.zeros(n, h, w, device=dev)
        still = torch.zeros_like(found)
        if self.plane:
            # the road is level: where the line of sight meets it and nothing was splatted in front, read the road
            # the frame saw there (no rounding to depth cells, so lane markings keep their edges)
            reach = (-center[2] / dirs[..., 2].clamp(max=-1e-4)).clamp(max=200.)
            want = (dirs[..., 2] < -.02) & (reach < 90.) & ~(z < .9 * reach - .3)
            rgb, ok, source, still, _ = self._lookup_all(colors, maps, to_frames(center + dirs * reach[..., None]), only, True)
            found = want & ok
        target = center + dirs * torch.where(splat, z, 1.)[..., None]
        color, ok, src, st_, flat = self._lookup_all(colors, maps, to_frames(target), only, False)
        if self.safe_px > 0:
            # where would the pixel land if the camera's depth were 10 % longer?
            ex, ey, ez = self.origins[0]
            qx, qy = cf * ex - sf * ey + fx - pose[0], sf * ex + cf * ey + fy - pose[1]
            eye = torch.stack((ct * qx + st * qy, -st * qx + ct * qy, ez.expand_as(qx)), -1).view(n, 1, 1, 3)
            far = (eye + 1.1 * (target - eye)) - center
            near = target - center

            def pixel(q):
                e = (q @ forward).clamp_min(.01)
                return torch.stack((((q @ right) / (e * slope * aspect)) * w / 2, -((q @ up) / (e * slope)) * h / 2), -1)
            shift = (pixel(far) - pixel(near)).norm(dim=-1) * (256 / w)
            usual = torch.where(flat, self.errors[0], self.errors[1]) / .10
            ok &= shift * usual <= self.safe_px
        ok &= splat & ~found
        rgb = torch.where(ok[:, None], color, rgb)
        source = torch.where(ok, src, source)
        still = torch.where(ok, st_, still)
        found |= ok

        # the sky of the current tick, where its cameras see no surface along the same direction
        sky = torch.zeros(1, 3, h, w, device=dev)
        sky_ok = torch.zeros(1, h, w, dtype=torch.bool, device=dev)
        want = (~splat[-1] & (dirs[..., 2] > -.02))[None]
        points = (center + 5000. * dirs)[None]
        for k in (1, 0):
            grid, half, inside = _grids(points, CAMS[k])
            near = F.grid_sample(maps[k][-1:, 0:1], half, mode="nearest", padding_mode="border", align_corners=False)[:, 0]
            good = inside & (near == 0) & ~sky_ok & want
            sky = torch.where(good[:, None], F.grid_sample(colors[k][-1:], grid, mode="bilinear", padding_mode="border",
                                                           align_corners=False), sky)
            sky_ok |= good
        sky, sky_ok = sky[0], sky_ok[0]

        # sticky: a static surface keeps the frame that drew it until a frame saw it from `closer` times nearer
        allow = allow & ~sky_ok
        offer = torch.where(found[:-1] & allow, source[:-1] * self.closer, torch.inf)
        held = torch.full((h, w), torch.inf, device=dev)                         # camera distance of the frame that holds a pixel
        who = torch.full((h, w), -1, dtype=torch.long, device=dev)
        for k in range(n - 1):
            take = offer[k] < held
            held = torch.where(take, source[k], held)
            who = who.masked_fill(take, k)
        now = found[-1] & (~still[-1] | (source[-1] * self.closer < held))
        who = who.masked_fill(now, n - 1)
        covered = who >= 0
        out = rgb.gather(0, who.clamp_min(0).expand(1, 3, h, w))[0]
        sky_ok &= ~covered
        out = torch.where(sky_ok, sky, out)
        covered |= sky_ok
        if self.despeckle:
            # a lone covered pixel among empty ones is a stray splat
            near = F.avg_pool2d(covered[None, None].float(), 3, 1, 1)[0, 0] * 9 - covered.float()
            covered &= near >= 2
        return out[None], covered[None, None], (now & covered)[None, None]


def _project(cam, forward, right, down):
    """Pixel position (u, v) of points given relative to a camera (forward, right, down), and whether in its image."""
    pitch = math.radians(cam.pitch_deg)
    if cam.projection == "cylindrical":
        f = cam.width / math.radians(cam.fov_deg)
        horizontal = torch.hypot(forward, right)
        u = torch.atan2(right, forward) * f + cam.width / 2
        v = down / horizontal.clamp_min(1e-5) * f + (cam.height / 2 - f * math.tan(pitch))
        valid = horizontal > 1e-5
    else:
        f = (cam.width / 2) / math.tan(math.radians(cam.fov_deg) / 2)
        depth = torch.add(forward * math.cos(pitch), down, alpha=math.sin(pitch))
        inverse = depth.clamp_min(1e-5).reciprocal() * f
        u = right * inverse + (cam.width / 2 - .5)
        v = torch.add(down * math.cos(pitch), forward, alpha=-math.sin(pitch)) * inverse + (cam.height / 2 - .5)
        valid = depth > 1e-5
    return u, v, valid & (u > -.5) & (u < cam.width - .5) & (v > -.5) & (v < cam.height - .5)


def _draw(points, keep, colors0, colors1, maps0, maps1, dirs, straight, allow, splat_m, turn, offsets, eye, order,
          active, now, center, sky_points, *, size, radius, ku, kv, tolerance, closer, safe_px, errors, plane, despeckle,
          same_origin):
    """The whole picture from fixed-shape tensors (so it can also be compiled into a few fused kernels).

    points (n, 2 * 160 * 320, 3) ego points of every slot and keep (n, same) which of them count; colours and maps of
    both cameras; dirs (cells, 3) the lines of sight in the view's ego frame, straight: the same in the view camera's
    axes; allow (cells,); the per-slot matrices of PixelMemoryLean._matrices; order (n,) the slots oldest first with
    active (n,) marking the real ones; now (1,) the current slot; center (3,) of the view; sky_points (1, h, w, 3)."""
    h, w = size
    n = points.shape[0]
    cells = h * w
    dev = points.device
    colors, maps = (colors0, colors1), (maps0, maps1)

    # every frame's depth points in the view (right, up, forward of the view camera), one z-buffer a frame
    x, y, zz = points.unbind(-1)
    m = splat_m[:, :, None, :]

    def axis(j):
        return torch.addcmul(torch.addcmul(torch.addcmul(m[:, 3, :, j], x, m[:, 0, :, j]), y, m[:, 1, :, j]), zz, m[:, 2, :, j])
    cx, cy, depth = axis(0), axis(1), axis(2)
    inverse = depth.clamp_min(.01).reciprocal()
    u = cx * (inverse * ku) + (w / 2 - .5)
    v = cy * (inverse * kv) + (h / 2 - .5)
    r = torch.where(keep & (depth > .05), torch.hypot(torch.hypot(cx, cy), depth), torch.inf)
    per = points.shape[1] // 2
    z = None
    for k in range(2):
        pad = radius[k]
        hp, wp = h + 2 * pad + 2, w + 2 * pad + 2                                # one more ring takes what misses the image
        part = slice(k * per, (k + 1) * per)
        xs = (u[:, part] + (pad + 1)).clamp(0, wp - 1).round()
        ys = (v[:, part] + (pad + 1)).clamp(0, hp - 1).round()
        cell = (ys * wp + xs + torch.arange(n, device=dev, dtype=torch.float32).view(n, 1) * (hp * wp)).long()
        buffer = torch.full((n * hp * wp,), torch.inf, device=dev)
        buffer = buffer.scatter_reduce(0, cell.reshape(-1), r[:, part].reshape(-1), reduce="amin")
        buffer = buffer.view(n, 1, hp, wp)[:, :, 1:-1, 1:-1]
        if pad:                                                                  # a splat of this radius
            buffer = -F.max_pool2d(-buffer, 2 * pad + 1, 1)
        z = buffer if z is None else torch.minimum(z, buffer)
    z = z.reshape(n, cells)
    splat = torch.isfinite(z)

    # the lines of sight in each frame's camera axes (forward, right, down)
    dx, dy, dz = dirs.unbind(-1)
    lines = [torch.addcmul(torch.addcmul(dx * turn[:, 0, j, None], dy, turn[:, 1, j, None]), dz, turn[:, 2, j, None])
             for j in range(3)]

    def look(distance, road_only):
        """What every frame saw at `distance` (n or 1, cells) along the lines of sight: colour (n, 3, h, w), found,
        camera distance, the ground value of the cell (n, cells) and the static value of the current frame's cell."""
        result = None
        q = expected = None
        for k in (1, 0):                                                         # the narrow camera's pixels are denser
            if q is None or not same_origin:
                q = [torch.addcmul(offsets[k, :, j, None], lines[j], distance) for j in range(3)]
                expected = torch.hypot(torch.hypot(q[0], q[1]), q[2])
            cam = CAMS[k]
            pu, pv, valid = _project(cam, q[0], q[1], q[2])
            grid = torch.stack((pu * (2 / cam.width) + (1 / cam.width - 1), pv * (2 / cam.height) + (1 / cam.height - 1)), -1).view(n, h, w, 2)
            half = grid + grid.new_tensor((1 / cam.width, 1 / cam.height))
            near = F.grid_sample(maps[k][:, :3], half, mode="nearest", padding_mode="border", align_corners=False).view(n, 3, cells)
            good = valid & (near[:, 0] > 0) & ((near[:, 0] - expected).abs() <= expected * tolerance[0] + tolerance[1])
            if road_only:
                good = good & (F.grid_sample(maps[k][:, 3:4], half, mode="bilinear", padding_mode="border",
                                             align_corners=False).view(n, cells) > .6)
            color = F.grid_sample(colors[k], grid, mode="bilinear", padding_mode="border", align_corners=False)
            static = near[:, 1].index_select(0, now)[0]
            if result is None:
                result = (color, good, expected, near[:, 2], static)
            else:
                first = result[1]
                result = (torch.where(first.view(n, 1, h, w), result[0], color), first | good,
                          result[2] if same_origin else torch.where(first, result[2], expected),
                          torch.where(first, result[3], near[:, 2]), torch.where(first.index_select(0, now)[0], result[4], static))
        return result

    target = torch.where(splat, z, 1.)
    color, ok, src, flat, st = look(target, False)
    if safe_px > 0:
        # where would the pixel land if the camera's depth were 10 % longer?
        far = [torch.addcmul(eye[:, j, None] * -.1, straight[:, j] * 1.1, target) for j in range(3)]
        back = far[2].clamp_min(.01).reciprocal()
        shift = torch.hypot(far[0] * back * ku - straight[:, 0] / straight[:, 2] * ku,
                            far[1] * back * kv - straight[:, 1] / straight[:, 2] * kv) * (256 / w)
        ok = ok & (shift <= torch.where(flat > .5, safe_px * .10 / errors[0], safe_px * .10 / errors[1]))
    ok = ok & splat
    if plane:
        # the road is level: where the line of sight meets it and nothing was splatted in front, read the road the
        # frame saw there (no rounding to depth cells, so lane markings keep their edges)
        reach = (-center[2] / dz.clamp(max=-1e-4)).clamp(max=200.)
        want = (dz < -.02) & (reach < 90.) & ~(z < reach * .9 - .3)
        rgb, found, source, _, still = look(reach[None], True)
        found = found & want
        ok = ok & ~found
        rgb = torch.where(found.view(n, 1, h, w), rgb, color)
        source = torch.where(found, source, src)
        still = torch.where(found.index_select(0, now)[0], still, st)
        found = found | ok
    else:
        rgb, found, source, still = color, ok, src, st
    still = still > .5

    # the sky of the current tick, where its cameras see no surface along the same direction
    sky = torch.zeros(1, 3, h, w, device=dev)
    sky_ok = torch.zeros(1, h, w, dtype=torch.bool, device=dev)
    want = (~splat.index_select(0, now)[0] & (dz > -.02)).view(1, h, w)
    for k in (1, 0):
        grid, half, inside = _grids(sky_points, CAMS[k])
        near = F.grid_sample(maps[k].index_select(0, now)[:, 0:1], half, mode="nearest", padding_mode="border", align_corners=False)[:, 0]
        good = inside & (near == 0) & ~sky_ok & want
        sky = torch.where(good[:, None], F.grid_sample(colors[k].index_select(0, now), grid, mode="bilinear",
                                                       padding_mode="border", align_corners=False), sky)
        sky_ok = sky_ok | good
    sky, sky_ok = sky[0], sky_ok.view(cells)

    # sticky: a static surface keeps the frame that drew it until a frame saw it from `closer` times nearer
    allow = allow & ~sky_ok
    mine = source.index_select(0, order)                                         # oldest first; the padding offers nothing
    offer = torch.where(found.index_select(0, order) & allow & active[:, None], mine * closer, torch.inf)
    held = torch.full((cells,), torch.inf, device=dev)                           # camera distance of the frame that holds a pixel
    who = torch.full((cells,), -1, dtype=torch.long, device=dev)
    for k in range(n):
        take = offer[k] < held
        held = torch.where(take, mine[k], held)
        who = torch.where(take, order[k], who)
    current = found.index_select(0, now)[0] & (~still | (source.index_select(0, now)[0] * closer < held))
    who = torch.where(current, now[0], who)
    covered = (who >= 0).view(h, w)
    out = rgb.gather(0, who.clamp_min(0).view(1, 1, h, w).expand(1, 3, h, w))[0]
    sky_ok = sky_ok.view(h, w) & ~covered
    out = torch.where(sky_ok, sky, out)
    covered = covered | sky_ok
    if despeckle:
        # a lone covered pixel among empty ones is a stray splat
        near = F.avg_pool2d(covered[None, None].float(), 3, 1, 1)[0, 0] * 9 - covered.float()
        covered = covered & (near >= 2)
    return out[None], covered[None, None], (current.view(h, w) & covered)[None, None]


class PixelMemoryLean(PixelMemoryFast):
    """PixelMemoryFast with far fewer passes over the data; the same picture up to float rounding.

    The two ego transforms and the view projection of a depth point are one 3x4 matrix a frame, and a point on a line
    of sight is `distance * direction + offset` in each frame's camera axes, so placing the points takes a handful of
    passes. All slots are worked on in place (unused ones get a zero matrix and so see nothing), which keeps every
    shape fixed: compiled=True hands the drawing to torch.compile, which fuses the passes into a few kernels
    (the first pictures then take the compile time)."""
    def __init__(self, device, *, compiled=False, **options):
        super().__init__(device, **options)
        self.keep_now = self.points3 = None
        self.same_origin = bool(torch.equal(self.origins[0], self.origins[1]))
        self.draw = torch.compile(_draw, dynamic=False) if compiled else _draw

    @torch.inference_mode()
    def observe(self, colors, depth, logits, episode, t, delta):
        if self.episode != episode or self.time is None or not math.isclose(t - self.time, .1, abs_tol=1e-6):
            self.reset()
        else:
            dx, dy, yaw = (float(v) for v in delta)
            c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
            self.pose += (c * dx - s * dy, s * dx + c * dy, yaw)
        self.episode, self.time = episode, t
        if self.current is not None:
            last = self.keys[-1].pose if self.keys else None
            moved = last is None or math.hypot(*(self.current.pose[:2] - last[:2])) >= self.step \
                or abs(math.remainder(self.current.pose[2] - last[2], math.tau)) >= math.radians(10)
            self._push(self.keys if moved else self.recent, self.current)
            old = self.current.slot                                             # from now on only its static cells count
            for k in range(2):
                self.maps[k][old, 0] *= self.maps[k][old, 1]
            self.keep_now[old] = self.keep_static[old]
        probs = logits[0].float().softmax(1)
        size = depth.shape[-2:]
        moving = F.interpolate(probs[:, list(MOVING)].sum(1, keepdim=True), size=size, mode="bilinear", align_corners=False)
        static = F.max_pool2d(moving, 5, 1, 2)[:, 0] < self.moving_p
        road = F.interpolate(probs[:, list(ROAD)].sum(1, keepdim=True), size=size, mode="bilinear", align_corners=False)[:, 0]
        ground = F.interpolate(probs[:, list(GROUND)].sum(1, keepdim=True), size=size, mode="bilinear", align_corners=False)[:, 0]
        d = depth[0].float()
        if self.smooth:
            d = median3(d)
        if self.colors is None:
            n, dev = self.slots, self.device
            cells = self.directions.shape[1] * self.directions.shape[2]
            self.colors = [torch.zeros(n, *colors.shape[2:], device=dev) for _ in range(2)]          # (n, 3, 160, 320)
            self.maps = [torch.zeros(n, 4, *size, device=dev) for _ in range(2)]                    # usable depth, static, ground, road
            self.points3 = torch.zeros(n, 2 * cells, 3, device=dev)                                 # ego points, both cameras
            self.keep_static = torch.zeros(n, 2 * cells, dtype=torch.bool, device=dev)
            self.keep_now = torch.zeros_like(self.keep_static)
        slot = self.free.pop()
        full = d.repeat_interleave(2, 1).repeat_interleave(2, 2)                 # depth cell (i, j) is pixel (2i, 2j)
        for k in range(2):
            self.colors[k][slot] = colors[0, k].float()
            self.maps[k][slot] = torch.stack((d[k], static[k].float(), ground[k], road[k]))
        self.points3[slot] = (self.origins[:, None, None] + full[..., None] * self.directions).view(-1, 3)
        seen = (full > 0).view(-1)
        self.keep_now[slot] = seen
        self.keep_static[slot] = seen & static.repeat_interleave(2, 1).repeat_interleave(2, 2).view(-1)
        self.current = _Kept(slot, self.pose.copy(), t)

    def warm(self, view, size):
        """Draw one made-up tick and forget it: a compiled memory is then built before the drive starts."""
        dev = self.device
        h, w = CAMS[0].height, CAMS[0].width
        colors = torch.full((1, 2, 3, h, w), .5, device=dev)
        depth = torch.full((1, 2, h // 2, w // 2), 10., device=dev)
        logits = torch.zeros(1, 2, max(SEM.values()) + 1, h // 2, w // 2, device=dev)
        self.observe(colors, depth, logits, object(), 0., (0., 0., 0.))
        self.render(view, size)
        self.reset()
        self.episode = self.time = None

    def _matrices(self, view, frames):
        """Per slot, in float64 on the CPU: the 4x3 matrix that takes homogeneous ego points of the frame to the view
        camera's axes (right, up, forward); the 3x3 matrix and offset that take `distance * line of sight + offset`
        of the view to the frame's camera axes (forward, right, down); the frame's camera in the view camera's axes."""
        v = view[0].double().cpu().numpy()
        center, forward, up = v[0:3], v[3:6], v[6:9]
        basis = np.stack((np.cross(forward, up), up, forward))
        pose = self.current.pose
        ct, st = math.cos(pose[2]), math.sin(pose[2])
        n = self.slots
        splat = np.zeros((n, 4, 3))
        turn = np.zeros((n, 3, 3))
        offset = np.zeros((2, n, 3))
        eye = np.zeros((n, 3))
        origins = self.origins.double().cpu().numpy()
        flip = np.diag((1., -1., -1.))                                           # ego (x, y, z) -> (forward, right, down)
        for f in frames:
            a = f.pose[2] - pose[2]
            rotation = np.array(((math.cos(a), -math.sin(a), 0.), (math.sin(a), math.cos(a), 0.), (0., 0., 1.)))
            dx, dy = f.pose[0] - pose[0], f.pose[1] - pose[1]
            shift = np.array((ct * dx + st * dy, -st * dx + ct * dy, 0.))        # the frame's origin in the view's ego frame
            splat[f.slot, :3] = (basis @ rotation).T
            splat[f.slot, 3] = basis @ (shift - center)
            turn[f.slot] = (flip @ rotation.T).T
            for k in range(2):
                offset[k, f.slot] = flip @ (rotation.T @ (center - shift) - origins[k])
            eye[f.slot] = basis @ (rotation @ origins[0] + shift - center)
        return basis, splat, turn, offset, eye

    @torch.inference_mode()
    def render(self, view, size, *, history_allowed=None, full=.995):
        if self.current is None:
            raise ValueError("observe a driving tick first")
        h, w = size
        dev = self.device
        n = self.slots
        dirs = (ray_points(view, h, w, (1.,))[0, 1] - view[0, :3]).reshape(h * w, 3)     # unit lines of sight
        scale = w / 256
        radius = (max(1, math.ceil(scale)), max(0, math.ceil(scale) - 1))
        allow = torch.ones(h * w, dtype=torch.bool, device=dev) if history_allowed is None else history_allowed.reshape(h * w)
        older = sorted((f for f in (*self.recent, *self.keys) if f.time < self.current.time), key=lambda f: f.time)
        self.used = len(older)
        basis, splat_m, turn, offset, eye = self._matrices(view, (*older, self.current))

        def tensor(x):
            return torch.tensor(x, dtype=torch.float32, device=dev)
        slope = math.tan(math.radians(float(view[0, 9])) / 2)
        aspect = float(view[0, 10])
        order = torch.zeros(n, dtype=torch.long, device=dev)
        order[:len(older)] = torch.tensor([f.slot for f in older], dtype=torch.long, device=dev)
        active = torch.arange(n, device=dev) < len(older)
        now = torch.tensor([self.current.slot], device=dev)
        return self.draw(self.points3, self.keep_now, self.colors[0], self.colors[1], self.maps[0], self.maps[1], dirs,
                         torch.matmul(dirs, tensor(basis.T)), allow, tensor(splat_m), tensor(turn), tensor(offset), tensor(eye),
                         order, active, now, view[0, 0:3].float(), (view[0, 0:3] + 5000. * dirs).view(1, h, w, 3),
                         size=(h, w), radius=radius, ku=w / (2 * slope * aspect), kv=-h / (2 * slope),
                         tolerance=tuple(self.tolerance), closer=self.closer, safe_px=self.safe_px, errors=tuple(self.errors),
                         plane=self.plane, despeckle=self.despeckle, same_origin=self.same_origin)


class PixelMemoryCompiled(PixelMemoryLean):
    def __init__(self, device, **options):
        super().__init__(device, compiled=True, **options)


FAST = ("PixelMemoryFast", "PixelMemoryLean", "PixelMemoryCompiled")
