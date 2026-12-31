"""Dataset shards: JPEG/PNG bytes packed into flat numpy buffers (fork-friendly)."""
from __future__ import annotations

import glob
import json
import math
import os
import struct
import zipfile

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from keisim.config import CMD_RIGHT, ROUTE_PTS, SEM, TL_RED, EnvConfig
from keisim.expert import (BOX_IN, BOX_MARGIN, CROSSING_B, CROSSING_V, STOP_SIGN_MARGIN, STOP_SIGN_V, STOP_SIGN_ZONE,
                           TL_MARGIN, YIELD_GAP, Expert, stop_profile, target_for_speed)

LABEL_KEYS = ("cmd", "tp", "path", "speed", "tl", "v", "reason", "town", "episode", "step", "weather", "virtual")
# inputs of the expert's traffic-light decision (keisim.expert.target_for_speed); shards recorded before
# these existed load with cf_ok = False and are never relabelled
CF_KEYS = ("target_nolight", "lt_over", "lt_d", "lt_st", "lt_trem", "lt_blocked")
# auxiliary labels (recorded since 2026-10, NaN where missing or not applicable)
AUX_KEYS = ("yield_tta",)        # earliest arrival [s] of a car with priority at the next right turn that gives way
AUX_DEFAULTS = {"yield_tta": np.float32(np.nan)}
CF_DEFAULTS = {"target_nolight": np.float32(np.nan), "lt_over": False, "lt_d": np.float32(np.nan), "lt_st": np.int8(3),
               "lt_trem": np.float32(np.nan), "lt_blocked": False}
# 止まれ (keisim.expert.target_for_speed): the pending stop line ahead [m] and the target without it; recorded since
# 2026-10-24, NaN where missing (older shards keep their light counterfactuals: these keys are optional)
SS_KEYS = ("ss_d", "ss_go")
SS_DEFAULTS = {"ss_d": np.float32(np.nan), "ss_go": np.float32(np.nan)}
# the stop line to the junction's entry [m] (label version 7's box rule, keisim.expert.light_stop); recorded since
# 2026-11-06, NaN where missing (target_for_speed then takes keisim.expert.BOX_IN)
SS_KEYS += ("lt_in",)
SS_DEFAULTS["lt_in"] = np.float32(np.nan)
SS_STAND_PROB = 0.5     # counterfactual frames before a pending stop line: chance of the speed 0 (standing at it)
# the ego's one piece of memory (memory-input models): how far it has driven since it last stood (v < STAND_V), as
# the expert remembers a stop made at a 止まれ line. Without it a single frame cannot tell a car that is still to stop
# from one moving off after its stop, a few metres on. Recorded since 2026-10-24 (stand_m); for older shards it is
# rebuilt as 0 (standing) / STAND_CAP (moving) where that cannot change a label (towns without stop lines), else
# unknown (NaN)
MEM_KEYS = ("stand_m",)
# right arrows (TownConfig.right_arrow): the ego's lane has a lit right arrow (the expert's tl then reads green).
# Recorded since round 15 (2026-11-29); False where missing
ARROW_KEYS = ("arrow",)
# visible-only light labels (round 15, DrivingDataset tl_visible): the expert's light (tl 0-2) counts only when a lamp
# of its colour is in the segmentation (half resolution) of one of the cameras, else it is TL_NONE (3); a lit right
# arrow of the ego's lane (arrow) is the class TL_ARROW (4), when its green lamp is visible. Seen-or-not is what the
# camera shows: a light hidden behind a truck or above the image and a junction without lights are the same "none"
TL_ARROW = 4
N_TL_VISIBLE = 5
SEG_LAMP = {0: SEM["tl_red"], 1: SEM["tl_yellow"], 2: SEM["tl_green"], 4: SEM["tl_green"]}     # tl class -> its lamp


def visible_tl(tl, arrow, segs):
    """The visible-only light label of a frame: tl (the expert's, 0-3), arrow (the ego's lane has a lit right arrow),
    segs: the frame's segmentation images (every camera)."""
    tl = int(tl)
    if tl == 3:
        return 3
    if arrow and tl == 2:
        tl = TL_ARROW
    lamp = SEG_LAMP[tl]
    return tl if any((s == lamp).any() for s in segs) else 3


# the route ahead (route-input models, navigation P3; collect.py --route_input, KeiEnv.route_input): ROUTE_PTS points
# in the frame of the frame's camera, and the distance to the destination the car stops at (inf: none). load_shards
# has them when a shard has them (NaN for the shards without: the model then gets its "unknown" embedding)
ROUTE_KEYS = ("route", "goal_d")
GOAL_NONE = 1e4     # m: goal_d of a frame without a destination to stop at (inf in the shards)
# STAND_V (= STOP_SIGN_V), STAND_CAP and stand_update live in keipilot/safety.py (no torch, for the ONNX agent)
from .safety import STAND_CAP, STAND_V, stand_update  # noqa: E402,F401


class ShardWriter:
    """Accumulates frames and writes compressed shards."""

    def __init__(self, out_dir, prefix, frames_per_shard=2000, jpeg_quality=92, start=0):
        """start: index of the first shard written (a resumed collection continues after the shards it has)."""
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.prefix = out_dir, prefix
        self.fps, self.q = frames_per_shard, jpeg_quality
        self.k = start
        self.total = 0
        self._reset()

    def _reset(self):
        self.jpg, self.seg, self.prev = [], [], []
        self.extra = []                  # per extra camera of the rig: ([jpg], [seg])
        self.dep = []                    # per camera with a depth image: [png] (collect.py --depth)
        self.lab = {k: [] for k in LABEL_KEYS}

    def _jpg(self, rgb):
        return cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, self.q])[1].reshape(-1)

    @staticmethod
    def _seg(seg):
        seg_small = cv2.resize(seg, (seg.shape[1] // 2, seg.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
        return cv2.imencode(".png", seg_small, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].reshape(-1)

    @staticmethod
    def _dep(dep):
        """A depth image (uint16 codes, keisim/render/rays.py) at the labels' resolution and of the same pixels
        (_seg: every other pixel of every other row), as a 16 bit PNG."""
        small = cv2.resize(dep, (dep.shape[1] // 2, dep.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
        return cv2.imencode(".png", small, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].reshape(-1)

    def add(self, rgb, seg, prev=None, extra=(), dep=None, **labels):
        """prev: the same camera's frame from `history` seconds earlier (multi-frame models), None if unknown.
        extra: (rgb, seg) of the rig's other cameras (EnvConfig.extra_cameras), stored as jpg_c1, seg_c1, ...
        dep: the depth images of every camera (uint16 codes, full resolution), stored as dep, dep_c1, ...; a shard
        has them for all of its frames or for none."""
        if dep is not None:
            if not self.dep:
                assert not self.jpg, "every frame of a shard has depth, or none"
                self.dep = [[] for _ in dep]
            assert len(dep) == len(self.dep) == 1 + len(extra), "a depth image per camera"
            for dl, d in zip(self.dep, dep):
                dl.append(self._dep(d))
        else:
            assert not self.dep, "every frame of a shard has depth, or none"
        self.jpg.append(self._jpg(rgb))
        self.seg.append(self._seg(seg))
        if not self.extra:
            self.extra = [([], []) for _ in extra]
        assert len(extra) == len(self.extra), "every frame of a shard has the same cameras"
        for (jl, sl), (r, s) in zip(self.extra, extra):
            jl.append(self._jpg(r))
            sl.append(self._seg(s))
        if prev is not None:
            prev = self._jpg(prev)
        self.prev.append(np.zeros(0, np.uint8) if prev is None else prev)
        for k in LABEL_KEYS:
            self.lab[k].append(labels[k])
        for k in CF_KEYS + AUX_KEYS + SS_KEYS + MEM_KEYS + ARROW_KEYS + ROUTE_KEYS:
            if k in labels:
                self.lab.setdefault(k, []).append(labels[k])
        if len(self.jpg) >= self.fps:
            self.flush()

    def flush(self):
        if not self.jpg:
            return
        jo = np.concatenate([[0], np.cumsum([len(x) for x in self.jpg])]).astype(np.int64)
        so = np.concatenate([[0], np.cumsum([len(x) for x in self.seg])]).astype(np.int64)
        arrs = {k: np.asarray(v) for k, v in self.lab.items()}
        if any(len(x) for x in self.prev):
            arrs["jpg_prev"] = np.concatenate(self.prev)
            arrs["jpg_prev_off"] = np.concatenate([[0], np.cumsum([len(x) for x in self.prev])]).astype(np.int64)
        for c, (jl, sl) in enumerate(self.extra, 1):
            for key, xs in ((f"jpg_c{c}", jl), (f"seg_c{c}", sl)):
                arrs[key] = np.concatenate(xs)
                arrs[key + "_off"] = np.concatenate([[0], np.cumsum([len(x) for x in xs])]).astype(np.int64)
        for c, xs in enumerate(self.dep):
            key = "dep" if c == 0 else f"dep_c{c}"
            arrs[key] = np.concatenate(xs)
            arrs[key + "_off"] = np.concatenate([[0], np.cumsum([len(x) for x in xs])]).astype(np.int64)
        path = os.path.join(self.out_dir, f"{self.prefix}_{self.k:04d}.npz")
        np.savez(path, jpg=np.concatenate(self.jpg), jpg_off=jo, seg=np.concatenate(self.seg), seg_off=so, **arrs)
        self.total += len(self.jpg)
        self.k += 1
        self._reset()


def write_meta(out_dir, **meta):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f)


def _stop_profile(x, b=2.5):
    return 0.0 if x <= 0.25 else min(math.sqrt(2 * b * x), 0.8 * x + 0.2)


_YIELD, _CROSSING, _CROSSWALK = 6, 7, 9          # reasons (scripts/collect.py REASONS)


def relabel_v1(speed, reason):
    """Map label-version-1 target speeds (pure sqrt stopping profile, 2.0 m stop-line
    margin) onto the version-2 profile (sqrt + linear creep, 2.5 m margin).
    Exact whenever the stopping constraint was the binding one (reason code)."""
    out = speed.astype(np.float32).copy()
    for i in np.nonzero((reason == 2) | (reason == 3) | (reason == 4))[0]:
        x = float(speed[i]) ** 2 / 5.0
        if reason[i] == 4:
            x -= 0.5
        out[i] = _stop_profile(x) if speed[i] > 0 else 0.0
    return out


def relabel_wait_back(target, reason, yield_tta, back):
    """Target speeds recorded with the give-way rule's wait point at Lane.wait_s, as the expert gives them when it
    waits `back` m short of it (EnvConfig.expert_wait_back, collect.py --expert_wait_back). Where the wait point is
    what binds, the speed gives the distance to it, so the new target is exact: the reasons "yield", "crossing" (its
    徐行) and, with a crossing that gives way ahead (yield_tta), "crosswalk" (waiting there for the people on the
    exit's zebra). It is never higher than the old one, so no other rule takes over. Standing at the old wait point
    stays 0: the expert that waits further back does not set off from there either. Not covered, as the distance is
    not recorded: frames where another rule binds now and the nearer wait point would (a car ahead, a curve, the
    constant 徐行 after a 止まれ)."""
    out = np.asarray(target, np.float32).copy()
    stop = ((reason == _YIELD) | ((reason == _CROSSWALK) & np.isfinite(yield_tta))) & (out > 0)
    creep = (reason == _CROSSING) & (out > CROSSING_V)
    for i in np.nonzero(stop | creep)[0]:
        x = float(out[i])
        if stop[i]:         # the inverse of stop_profile (the smaller of a root and a line: the longer distance)
            left = max(x * x / (2 * Expert.B_COMF), (x - 0.2) / 0.8)
        else:               # of the 徐行 envelope
            left = (x * x - CROSSING_V ** 2) / (2 * CROSSING_B)
        left = max(left - back, 0.0)
        v = stop_profile(left, Expert.B_COMF)
        if creep[i]:
            v_x = math.sqrt(CROSSING_V ** 2 + 2 * CROSSING_B * left)
            v = min(v, v_x) if yield_tta[i] < YIELD_GAP else v_x
        out[i] = 0.0 if v < 0.3 else v
    return out


RED_OVER_V = 5.0        # m/s: red_entry_target, up to 3 m past the line (where exactly is not recorded, lt_over)


def red_entry(v, d, d_in):
    """Can a car at `v` m/s, `d` m before the stop line, still stop short of the junction's entry `d_in` m beyond the
    line (BOX_MARGIN before it), braking at 6 m/s^2? Numbers or arrays."""
    return d + d_in - BOX_MARGIN > v * v / (2 * 6.0) + 0.3


def red_entry_target(v, lab):
    """target_for_speed with the red rule of round 31 (docs/red_stop_round.md, train.py --red_rule entry). The expert
    drives on at red once 6 m/s^2 no longer stops it at the line, and models learned to speed up there although they
    read the light. Here red says stop as long as the car can stop before the junction's entry, a little past the line
    if need be; beyond that go, as before. Just past the line (lt_over) the same holds below RED_OVER_V, where the
    expert's rule says 3 m/s: a car that crosses the line braking is not told to speed up again. Amber stays as it is.
    Only labels change, at load time: the expert's driving and the evaluation do not."""
    target, d = target_for_speed(v, lab), float(lab["lt_d"])
    if lab["lt_over"] and v < RED_OVER_V:
        return 0.0
    if math.isfinite(d) and int(lab["lt_st"]) == TL_RED:
        d_in = float(lab.get("lt_in", math.nan))
        if red_entry(v, d, d_in if math.isfinite(d_in) else BOX_IN):
            target = min(target, stop_profile(d - TL_MARGIN, Expert.B_COMF))
    return 0.0 if target < 0.3 else target


RED_RULES = {"line": target_for_speed, "entry": red_entry_target}       # train.py --red_rule


def _npy_len(zf, key):
    """Length of array `key` of an open .npz (zipfile), from its .npy header without reading the data; 0 if absent."""
    try:
        info = zf.getinfo(key + ".npy")
    except KeyError:
        return 0
    with zf.open(info) as fp:
        version = np.lib.format.read_magic(fp)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        return read(fp)[0][0]


def _n_cams(zf):
    """Cameras of an open shard (zipfile): the first one plus its extra cameras jpg_c1, jpg_c2, ..."""
    names, c = set(zf.namelist()), 1
    while f"jpg_c{c}.npy" in names:
        c += 1
    return c


def _member_data(path, zf, key):
    """(offset, length) of the data of 1-D uint8 array `key` inside shard `path` (an open zipfile of it): np.savez
    stores its members uncompressed, so the bytes sit as they are in the file, after the member's local zip header
    and its .npy header. (0, 0) if the shard has no such array."""
    try:
        info = zf.getinfo(key + ".npy")
    except KeyError:
        return 0, 0
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{path}: {key} is compressed (np.savez_compressed); disk reading needs np.savez shards")
    with open(path, "rb") as fp:
        fp.seek(info.header_offset)
        head = fp.read(30)
        if head[:4] != b"PK\x03\x04":
            raise ValueError(f"{path}: no local zip header for {key}")
        n_name, n_extra = struct.unpack("<HH", head[26:30])
        fp.seek(info.header_offset + 30 + n_name + n_extra)
        version = np.lib.format.read_magic(fp)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = read(fp)
        if dtype != np.uint8 or len(shape) != 1:
            raise ValueError(f"{path}: {key} is not a 1-D uint8 array ({dtype}, {shape})")
        return fp.tell(), int(shape[0])


_MAPS = {}      # (path, inode, size, mtime) -> np.memmap of the whole shard file, shared by its arrays


def _shard_map(path):
    """The process's one read-only map of shard file `path` (each map holds a file descriptor). The soft limit of
    open files is raised towards the hard one when needed (the usual soft limit is 1024; a round's data has ~1000
    shard files)."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_ino, st.st_size, st.st_mtime_ns)
    if key not in _MAPS:
        try:
            import resource
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            if soft != resource.RLIM_INFINITY and len(_MAPS) + 256 > soft:
                want = 2 * soft + 256 if hard == resource.RLIM_INFINITY else min(hard, 2 * soft + 256)
                if want > soft:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        except (ImportError, ValueError, OSError):
            pass
        _MAPS[key] = np.memmap(path, np.uint8, "r")
    return _MAPS[key]


class ShardBytes:
    """A byte buffer of load_shards(..., mmap=True): one array key (jpg, seg, ...) of every shard, read from the
    shard files through np.memmap instead of copied into memory. It is sliced like the in-memory buffer, with the
    same global offsets (jpg_off, ...); a slice must lie within one shard, as every frame's bytes do. The pages
    read are file-backed (the kernel's page cache), so they do not count against the process's own memory and are
    dropped under memory pressure. Pickling (DataLoader workers started with spawn / forkserver) keeps only the
    file names and offsets and maps the files again."""

    def __init__(self, parts):
        """parts: (path, offset in the file, length) per shard, in the order of the global buffer."""
        self.parts = [(p, int(o), int(n)) for p, o, n in parts]
        self.starts = np.concatenate([[0], np.cumsum([n for _, _, n in self.parts])]).astype(np.int64)
        self._open()

    def _open(self):
        self.views = [_shard_map(p)[o:o + n] if n else np.zeros(0, np.uint8) for p, o, n in self.parts]

    def __getstate__(self):
        return {"parts": self.parts, "starts": self.starts}

    def __setstate__(self, st):
        self.parts, self.starts = st["parts"], st["starts"]
        self._open()

    def __len__(self):
        return int(self.starts[-1])

    @property
    def nbytes(self):
        return len(self)

    def __getitem__(self, s):
        if not isinstance(s, slice) or s.step not in (None, 1):
            raise TypeError("ShardBytes takes contiguous slices [a:b] only")
        a, b = int(s.start or 0), len(self) if s.stop is None else int(s.stop)
        if b <= a:
            return np.zeros(0, np.uint8)
        k = int(np.searchsorted(self.starts, a, side="right")) - 1
        base = int(self.starts[k])
        if b > self.starts[k + 1]:
            raise IndexError(f"slice [{a}:{b}] crosses a shard boundary")
        return np.asarray(self.views[k][a - base:b - base])

    def __array__(self, dtype=None, copy=None):
        out = np.concatenate([np.asarray(v) for v in self.views]) if self.views else np.zeros(0, np.uint8)
        return out if dtype is None else out.astype(dtype)


def load_shards(dirs, with_prev=True, mmap=False):
    """All shards of `dirs` in memory. The byte buffers (jpg, seg, jpg_prev; ~45 GB for v0.7's data) are allocated
    once from the shard headers and filled in place, so loading peaks at about the data size instead of twice that.
    with_prev=False skips the earlier frames (a quarter of the bytes) for single-frame models.
    Shards of a camera rig also hold jpg_c1 / seg_c1, ... (data["n_cams"] cameras); all shards need the same rig.
    mmap=True leaves the byte buffers on disk (ShardBytes, read through np.memmap): only the labels and offsets are
    in memory, and the buffers are sliced with the same offsets, so the frames are the same as with mmap=False.
    Shards with depth images (collect.py --depth: dep, dep_c1, ...): data["depth"] is True and the buffers are
    loaded when every shard has them; otherwise the data is what it is without them."""
    files = []
    dir_version, dir_renderer, dir_back, dir_osm = {}, {}, {}, {}
    for d in dirs if isinstance(dirs, (list, tuple)) else [dirs]:
        fs = sorted(glob.glob(os.path.join(d, "*.npz")))
        files += fs
        meta = os.path.join(d, "meta.json")
        m = json.load(open(meta)) if os.path.exists(meta) else {}
        for f in fs:
            dir_version[f] = m.get("label_version", 1)
            dir_renderer[f] = m.get("renderer", "keisim")
            dir_back[f] = float(m.get("expert_wait_back", 0.0))
            dir_osm[f] = bool(m.get("osm_towns"))
    if not files:
        raise FileNotFoundError(f"no shards in {dirs}")
    sizes, cams, where = [], [], []
    depth = True
    for f in files:
        with zipfile.ZipFile(f) as zf:
            depth = depth and "dep.npy" in zf.namelist()
    for f in files:
        with zipfile.ZipFile(f) as zf:
            cams.append(_n_cams(zf))
            keys = ("jpg", "seg", "jpg_prev") + tuple(f"{k}_c{c}" for c in range(1, cams[-1]) for k in ("jpg", "seg"))
            if depth:
                keys += ("dep",) + tuple(f"dep_c{c}" for c in range(1, cams[-1]))
            if mmap:
                where.append([_member_data(f, zf, k) if (k != "jpg_prev" or with_prev) else (0, 0) for k in keys])
                sizes.append(tuple(n for _, n in where[-1]))
            else:
                sizes.append(tuple(_npy_len(zf, k) if (k != "jpg_prev" or with_prev) else 0 for k in keys))
    n_cams = cams[0]
    if any(c != n_cams for c in cams):
        raise ValueError(f"shards of different camera rigs ({sorted(set(cams))} cameras) in {dirs}")
    extra_keys = tuple(f"{k}_c{c}" for c in range(1, n_cams) for k in ("jpg", "seg"))
    if depth:           # read like the extra cameras' buffers
        extra_keys += ("dep",) + tuple(f"dep_c{c}" for c in range(1, n_cams))
    total = np.sum(np.array(sizes, np.int64), axis=0)
    buf_keys = ("jpg", "seg", "jpg_prev") + extra_keys
    if mmap:            # the shards' own bytes, in file order; filled below only with the offsets
        buf = {k: ShardBytes([(f, *where[fi][j]) for fi, f in enumerate(files)]) for j, k in enumerate(buf_keys)}
    else:
        buf = {k: np.empty(int(n), np.uint8) for k, n in zip(buf_keys, total)}
    xo, xbase = {k: [] for k in extra_keys}, dict.fromkeys(extra_keys, 0)
    jo, so, src = [], [], []
    po, pbase = [], 0
    lab = {k: [] for k in LABEL_KEYS + CF_KEYS + AUX_KEYS + SS_KEYS + MEM_KEYS + ARROW_KEYS + ROUTE_KEYS}
    n_shard = []
    cf_ok = []
    jbase = sbase = 0
    for fi, f in enumerate(files):
        z = np.load(f)
        nj, ns, npv = sizes[fi][:3]
        src.append(np.full(len(z["jpg_off"]) - 1, fi, np.int32))
        if not mmap:
            buf["jpg"][jbase:jbase + nj] = z["jpg"]
            buf["seg"][sbase:sbase + ns] = z["seg"]
        jo.append(z["jpg_off"][:-1] + jbase)
        so.append(z["seg_off"][:-1] + sbase)
        jbase += nj
        sbase += ns
        for key, nx in zip(extra_keys, sizes[fi][3:]):
            if not mmap:
                buf[key][xbase[key]:xbase[key] + nx] = z[key]
            xo[key].append(z[key + "_off"][:-1] + xbase[key])
            xbase[key] += nx
        n_frames = len(z["jpg_off"]) - 1
        if npv:
            if not mmap:
                buf["jpg_prev"][pbase:pbase + npv] = z["jpg_prev"]
            po.append(z["jpg_prev_off"][:-1] + pbase)
            pbase += npv
        else:                                        # no history recorded (or not loaded): zero-length entries
            po.append(np.full(n_frames, pbase, np.int64))
        for k in LABEL_KEYS:
            lab[k].append(z[k])
        n_f = len(z["jpg_off"]) - 1
        has_cf = all(k in z for k in CF_KEYS)
        for k in CF_KEYS:
            lab[k].append(z[k] if has_cf else np.full(n_f, CF_DEFAULTS[k]))
        for k in AUX_KEYS:
            lab[k].append(z[k] if k in z else np.full(n_f, AUX_DEFAULTS[k]))
        for k in SS_KEYS:
            lab[k].append(z[k] if k in z else np.full(n_f, SS_DEFAULTS[k]))
        lab["stand_m"].append(z["stand_m"].astype(np.float32) if "stand_m" in z else np.full(n_f, np.nan, np.float32))
        lab["arrow"].append(z["arrow"].astype(bool) if "arrow" in z else np.zeros(n_f, bool))
        for k in ROUTE_KEYS:                    # None: not recorded (filled below if another shard has it)
            lab[k].append(z[k].astype(np.float32) if k in z else None)
        n_shard.append(n_f)
        cf_ok.append(np.full(n_f, has_cf))
    data = {
        "jpg": buf["jpg"], "jpg_off": np.concatenate(jo + [np.array([jbase])]),
        "seg": buf["seg"], "seg_off": np.concatenate(so + [np.array([sbase])]),
        "jpg_prev": buf["jpg_prev"], "jpg_prev_off": np.concatenate(po + [np.array([pbase])]),
        "n_cams": n_cams,
    }
    if depth:
        data["depth"] = True
    for key in extra_keys:
        data[key], data[key + "_off"] = buf[key], np.concatenate(xo[key] + [np.array([xbase[key]])])
    for k in LABEL_KEYS + CF_KEYS + AUX_KEYS + SS_KEYS + MEM_KEYS + ARROW_KEYS:
        data[k] = np.concatenate(lab[k])
    # the route ahead: only when a shard has it (the samples then carry it; NaN, "unknown", for the shards without)
    if any(x is not None for x in lab["route"]):
        data["route"] = np.concatenate([x if x is not None else np.full((n, ROUTE_PTS, 2), np.nan, np.float32)
                                        for x, n in zip(lab["route"], n_shard)])
        data["goal_d"] = np.concatenate([x if x is not None else np.full(n, np.nan, np.float32)
                                         for x, n in zip(lab["goal_d"], n_shard)])
    data["cf_ok"] = np.concatenate(cf_ok)
    data["src"] = np.concatenate(src)
    # stand_m of shards recorded without it: where no label depends on it (no 止まれ line in the whole directory),
    # 0 when standing, else "not stood lately"; before stop lines it stays unknown
    file_dir = np.array([os.path.dirname(os.path.abspath(f)) for f in files])
    stop_dirs = set(file_dir[np.unique(data["src"][data["reason"] == 8])])
    rebuild = np.isnan(data["stand_m"]) & ~np.isin(data["src"], [i for i, d in enumerate(file_dir) if d in stop_dirs])
    data["stand_m"][rebuild] = np.where(data["v"][rebuild] < STAND_V, 0.0, STAND_CAP)
    version = np.array([dir_version[f] for f in files])[data["src"]]
    v1 = version < 2
    if v1.any():
        data["speed"] = data["speed"].astype(np.float32)
        data["speed"][v1] = relabel_v1(data["speed"][v1], data["reason"][v1])
    data["label_version"] = version
    # label version 6 (keisim.expert): 徐行 (CROSSING_V) from a 止まれ line's stop zone on, up to the wait point.
    # Older frames in the zone (a pending line within it) only differ in the counterfactual "standing at the line"
    # (ss_go), which takes the cap exactly. Past the stop the recorded inputs cannot place a frame before or after
    # the wait point: in directories with 止まれ lines, a frame after a stand within the last STAND_CAP m, with a
    # crossing ahead that gives way and no line pending, may be stale (stale_creep; train.py drops it). All of them
    # go, whatever their label: dropping only the faster ones (mc5) left the waits, 43 % of what remained of rounds
    # 1-3's KeiSim frames there against 13 % in label version 6 frames, and mc5 hesitated after its 止まれ stops
    old = version < 6
    zone = old & np.isfinite(data["ss_d"]) & (data["ss_d"] <= STOP_SIGN_MARGIN + STOP_SIGN_ZONE)
    data["ss_go"][zone] = np.minimum(data["ss_go"][zone], CROSSING_V)
    in_stop_dir = np.isin(data["src"], [i for i, d in enumerate(file_dir) if d in stop_dirs])
    data["stale_creep"] = (old & in_stop_dir & np.isnan(data["ss_d"]) & np.isfinite(data["yield_tta"]) &
                           (data["stand_m"] < STAND_CAP))
    # the wait point of the give-way rule (EnvConfig.expert_wait_back, collect.py --expert_wait_back): when directories
    # recorded with different ones are loaded together, all of them get the labels of the one furthest back. Without
    # that the same approach to a right turn says "on to the wait point" in one directory and "stop 2 m before it" in
    # another. Not in real towns' right turns: they wait at the junction's entry or before it, which the option leaves
    # as it is (theirs to the left and straight on, out of a minor road, do move)
    back = np.array([dir_back[f] for f in files])
    short = (back.max() - back)[data["src"]]
    real_right = np.array([dir_osm[f] for f in files])[data["src"]] & (data["cmd"] == CMD_RIGHT)
    data["wait_back_relabelled"] = np.zeros(len(short), bool)
    for b in np.unique(short[short > 0]):
        sel = np.nonzero((short == b) & ~real_right)[0]
        speed = data["speed"][sel]
        for k in ("speed", "target_nolight", "ss_go"):
            data[k] = data[k].astype(np.float32)
            data[k][sel] = relabel_wait_back(data[k][sel], data["reason"][sel], data["yield_tta"][sel], float(b))
        data["wait_back_relabelled"][sel] = data["speed"][sel] != speed
    data["keiview"] =np.array([dir_renderer[f] == "keiview" for f in files])[data["src"]]
    data["on_policy"] = np.array([os.path.basename(files[i]).startswith("dagger") for i in range(len(files))])[data["src"]]
    return data, files


# the future head's look-ahead (control steps at 10 Hz: 0.4 / 1.0 / 1.6 / 2.0 s). Even: collect.py records a frame
# only at steps that are multiples of --every (2 in every data set so far), so an odd look-ahead never finds one
FUTURE_HORIZONS = (4, 10, 16, 20)
STEP_S = EnvConfig().dt * EnvConfig().action_repeat      # s per control step (the labels' `step`)
FUTURE_VAL_S = 1.0      # validation takes the look-ahead closest to this (the shorter of two equally close ones)


def episode_groups(data, files):
    """Episode id (0, 1, ...) of every frame of load_shards(dirs) -> (data, files): one per data directory's
    (town, episode) pair."""
    dirs = np.array([os.path.dirname(os.path.abspath(f)) for f in files])
    _, dir_id = np.unique(dirs, return_inverse=True)
    keys = np.stack([dir_id.reshape(-1)[data["src"]].astype(np.int64), np.asarray(data["town"]).astype(np.int64),
                     np.asarray(data["episode"]).astype(np.int64)], 1)
    _, grp = np.unique(keys, axis=0, return_inverse=True)
    return grp.reshape(-1).astype(np.int64)


# the give-way reasons of tools/hold_delay_report.py's group "give" (scripts/collect.py REASONS)
GIVE_REASONS = (6, 7, 8, 5)         # yield, crossing, stop_sign, junction_blocked


def give_stops(data, files, window_s=1.5, reasons=GIVE_REASONS, stop_v=0.5, move_v=1.0):
    """The moments a give-way stop is decided (roadmap 2m, 2o): frames where the expert's target (the label `speed`)
    is at most stop_v m/s with a reason in `reasons` while the car still moves faster than move_v m/s. In round 20's
    sets they were about 0.2 % of the frames, and the model ran on through two of three such moments in Sapporo
    (tools/hold_delay_report.py --group give: the same stop_v and move_v). Returns (key, near): key marks those frames,
    near the frames of the same episode within window_s s of one of them (key included)."""
    speed, v = np.asarray(data["speed"], np.float32), np.asarray(data["v"], np.float32)
    key = np.isin(data["reason"], reasons) & (speed <= stop_v) & (v > move_v)
    near = key.copy()
    if not key.any() or window_s <= 0:
        return key, near
    grp = episode_groups(data, files)
    step = np.asarray(data["step"]).astype(np.int64)
    win = int(round(window_s / STEP_S))
    order = np.lexsort((step, grp))
    g, s, k = grp[order], step[order], key[order]
    starts = np.r_[0, np.nonzero(np.diff(g))[0] + 1]
    ends = np.r_[starts[1:], len(g)]
    for a, b in zip(starts, ends):
        ks = s[a:b][k[a:b]]
        if not len(ks):
            continue
        ss = s[a:b]
        lo = np.searchsorted(ks, ss - win, side="left")      # the first key step at or after this frame's step - win
        hit = (lo < len(ks)) & (ks[np.minimum(lo, len(ks) - 1)] <= ss + win)
        near[order[a:b][hit]] = True
    return key, near


def future_index(data, files, horizons=FUTURE_HORIZONS):
    """The future frames of load_shards' frames, for an auxiliary head that predicts the segmentation `h` control
    steps ahead: fut[i, j] is the frame of the same episode recorded horizons[j] steps after frame i, or -1. An
    episode is a data directory's (town, episode) pair (the directory keeps apart twins from the same seeds in other
    sets; a _half directory's episodes are only cut where its shards are). Both frames must come from the real
    camera (virtual False): a virtual frame's displaced camera is drawn anew for every frame, so it would not match
    the other end. An episode with a step recorded twice is left without futures (two recordings mixed up).
    Returns (fut (N, len(horizons)) int64, info: counts of episodes and of those with repeated steps)."""
    step = np.asarray(data["step"]).astype(np.int64)
    n = len(step)
    if n and (step.min() < 0 or step.max() + max(horizons) >= 1 << 32):
        raise ValueError("steps out of range")
    grp = episode_groups(data, files)
    key = (grp << 32) | step
    sk = np.sort(key)
    dup_grp = np.unique(sk[1:][np.diff(sk) == 0] >> 32)
    real = ~np.asarray(data["virtual"]).astype(bool) & ~np.isin(grp, dup_grp)
    ridx = np.nonzero(real)[0]
    o = np.argsort(key[ridx], kind="stable")
    ridx = ridx[o]
    rkey = key[ridx]
    fut = np.full((n, len(horizons)), -1, np.int64)
    if len(ridx):
        for j, h in enumerate(horizons):
            q = rkey + int(h)
            pos = np.minimum(np.searchsorted(rkey, q), len(rkey) - 1)
            hit = rkey[pos] == q
            fut[ridx[hit], j] = ridx[pos[hit]]
    info = {"episodes": int(grp.max()) + 1 if n else 0, "episodes_repeated_steps": int(len(dup_grp)),
            "frames_repeated_steps": int(np.isin(grp, dup_grp).sum())}
    return fut, info


class DrivingDataset(Dataset):
    """cf_prob: chance that a training frame with recorded light-decision inputs gets a random ego speed and the
    expert's label for that speed (counterfactual). speed_drop: chance that the ego speed is hidden ("v_known"
    False) from any other training frame, against the inertia problem. A counterfactual speed is always shown,
    since its label depends on it.
    future: also return the future head's label, from data["fut_idx"] (future_index) and data["fut_dt"] (its
    look-aheads in s): fut_seg, the segmentation (every camera's) of the same episode's frame fut_dt s later, with
    fut_ok False and zeros where there is none; fut_v, the recorded ego speed (never a counterfactual one: the
    future frame was driven at it). Training frames take one of the look-aheads they have at random, the others
    the one closest to FUTURE_VAL_S. Without it the samples are as they were.
    tl_visible: the light label is visible_tl() (round 15: the lamp seen in a camera, right arrows as TL_ARROW),
    else the expert's tl.
    Data with depth images (load_shards: data["depth"]): the samples also have "dep", the depth codes of every camera
    at the labels' resolution ((h, w), rigs (K, h, w); int32, keisim/render/rays.py).
    Data with the route ahead (a shard of collect.py --route_input among them: data["route"]): the samples also have
    "route" (ROUTE_PTS, 2), "goal_d" (GOAL_NONE for no destination) and "route_known" (False for the frames recorded
    without it, which then hold zeros and GOAL_NONE).
    red_rule: the target speed at red, a key of RED_RULES ("line": the expert's own rule)."""

    def __init__(self, data, indices, train=True, cf_prob=0.0, speed_drop=0.0, cf_vmax=11.5, history_drop=0.0,
                 future=False, tl_visible=False, red_rule="line"):
        self.d = data
        self.target = RED_RULES[red_rule]
        self.tl_visible = tl_visible
        self.idx = np.asarray(indices)
        self.train = train
        self.cf_prob, self.speed_drop, self.cf_vmax = cf_prob, speed_drop, cf_vmax
        self.history_drop = history_drop
        self.future = future
        if future:
            self.fut_pref = np.argsort(np.abs(np.asarray(data["fut_dt"], np.float64) - FUTURE_VAL_S), kind="stable")

    def _future(self, i, seg, rng):
        """(fut_seg like seg, fut_ok, fut_dt [s]) of frame i; rng: pick the look-ahead at random (training)."""
        d = self.d
        fut = d["fut_idx"][i]
        have = np.nonzero(fut >= 0)[0]
        if not len(have):
            return np.zeros_like(seg), False, FUTURE_VAL_S
        j = int(rng.choice(have)) if rng is not None else int(next(j for j in self.fut_pref if fut[j] >= 0))
        f = int(fut[j])
        keys = ["seg"] + [f"seg_c{c}" for c in range(1, d.get("n_cams", 1))]
        segs = [cv2.imdecode(d[k][d[k + "_off"][f]:d[k + "_off"][f + 1]], cv2.IMREAD_UNCHANGED) for k in keys]
        return (np.stack(segs) if len(segs) > 1 else segs[0]), True, float(d["fut_dt"][j])

    def __len__(self):
        return len(self.idx)

    @staticmethod
    def _aug_params(rng):
        return {"a": rng.uniform(0.75, 1.25), "b": rng.uniform(-22, 22), "gain": rng.uniform(0.9, 1.1, 3).astype(np.float32),
                "sat": rng.uniform(0.6, 1.3) if rng.random() < 0.5 else None,
                "blur": rng.uniform(0.4, 1.0) if rng.random() < 0.25 else None,
                "noise": rng.uniform(1, 6) if rng.random() < 0.5 else None}

    def _augment(self, img, rng, p=None):
        """Photometric augmentation; pass the same `p` to give two frames of one sample the same look."""
        p = p or self._aug_params(rng)
        img = img.astype(np.float32) * p["a"] * p["gain"] + p["b"]
        if p["sat"] is not None:                         # saturation jitter
            g = img.mean(2, keepdims=True)
            img = g + (img - g) * p["sat"]
        if p["blur"] is not None:
            img = cv2.GaussianBlur(img, (0, 0), p["blur"])
        if p["noise"] is not None:
            img = img + rng.normal(0, p["noise"], img.shape).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    def __getitem__(self, k):
        i = int(self.idx[k])
        d = self.d
        img = cv2.imdecode(d["jpg"][d["jpg_off"][i]:d["jpg_off"][i + 1]], cv2.IMREAD_COLOR)
        seg = cv2.imdecode(d["seg"][d["seg_off"][i]:d["seg_off"][i + 1]], cv2.IMREAD_UNCHANGED)
        n_cams = d.get("n_cams", 1)
        extra = [(cv2.imdecode(d[f"jpg_c{c}"][d[f"jpg_c{c}_off"][i]:d[f"jpg_c{c}_off"][i + 1]], cv2.IMREAD_COLOR),
                  cv2.imdecode(d[f"seg_c{c}"][d[f"seg_c{c}_off"][i]:d[f"seg_c{c}_off"][i + 1]], cv2.IMREAD_UNCHANGED))
                 for c in range(1, n_cams)]
        v, speed, known = float(d["v"][i]), float(d["speed"][i]), True
        rng = None
        stand = float(d["stand_m"][i])
        cf = bool(d["cf_ok"][i])
        a, b = d["jpg_prev_off"][i], d["jpg_prev_off"][i + 1]
        prev = cv2.imdecode(d["jpg_prev"][a:b], cv2.IMREAD_COLOR) if b > a else None
        if self.train:
            rng = np.random.default_rng()
            p = self._aug_params(rng)
            img = self._augment(img, rng, p)
            if prev is not None:
                prev = None if rng.random() < self.history_drop else self._augment(prev, rng, p)
            extra = [(self._augment(e, rng), s) for e, s in extra]     # each camera its own look
            if cf and self.cf_prob > 0 and rng.random() < self.cf_prob:
                ss_d = float(d["ss_d"][i])
                if math.isfinite(ss_d) and ss_d <= STOP_SIGN_MARGIN + STOP_SIGN_ZONE and rng.random() < SS_STAND_PROB:
                    v = 0.0                     # standing at the 止まれ line: the stop is made, the label says go on
                else:
                    v = float(rng.uniform(0.0, self.cf_vmax))
                if v < STAND_V:                 # standing now; moving, the frame keeps its recorded past
                    stand = 0.0
            elif rng.random() < self.speed_drop:
                known = False
        if cf:          # label from the recorded decision inputs with the current rule (and the chosen speed)
            speed = self.target(v, {k: d[k][i] for k in CF_KEYS + SS_KEYS})
        stand_known = known and math.isfinite(stand)    # a hidden speed hides the memory too (it would give v = 0 away)
        tl = int(d["tl"][i])
        if self.tl_visible:
            tl = visible_tl(tl, d["arrow"][i], [seg] + [s for _, s in extra])
        img = img[:, :, ::-1].transpose(2, 0, 1).copy()  # BGR -> RGB, CHW, uint8
        has_prev = prev is not None
        prev = prev[:, :, ::-1].transpose(2, 0, 1).copy() if has_prev else np.zeros_like(img)
        if extra:       # camera rigs: (K, 3, H, W) and (K, H/2, W/2); no earlier frames
            img = np.stack([img] + [e[:, :, ::-1].transpose(2, 0, 1) for e, _ in extra])
            seg = np.stack([seg] + [s for _, s in extra])
            prev = np.zeros(1, np.uint8)
        fut = {}
        if self.future:
            fut_seg, fut_ok, fut_dt = self._future(i, seg, rng)
            fut = {"fut_seg": torch.from_numpy(fut_seg.astype(np.int64)), "fut_ok": torch.tensor(fut_ok),
                   "fut_dt": torch.tensor(fut_dt, dtype=torch.float32),
                   "fut_v": torch.tensor(float(d["v"][i]), dtype=torch.float32)}
        if "route" in d:            # the route ahead (route-input models): data with it recorded (load_shards)
            route, goal_d = d["route"][i], float(d["goal_d"][i])
            known = bool(np.isfinite(route).all()) and not math.isnan(goal_d)
            fut["route"] = torch.from_numpy(route if known else np.zeros((ROUTE_PTS, 2), np.float32))
            fut["goal_d"] = torch.tensor(min(goal_d, GOAL_NONE) if known else GOAL_NONE, dtype=torch.float32)
            fut["route_known"] = torch.tensor(known)
        if d.get("depth"):
            keys = ["dep"] + [f"dep_c{c}" for c in range(1, n_cams)]
            deps = [cv2.imdecode(d[k][d[k + "_off"][i]:d[k + "_off"][i + 1]], cv2.IMREAD_UNCHANGED) for k in keys]
            fut["dep"] = torch.from_numpy((np.stack(deps) if n_cams > 1 else deps[0]).astype(np.int32))
        return {
            "img": torch.from_numpy(img),
            "seg": torch.from_numpy(seg.astype(np.int64)),
            "cmd": torch.tensor(int(d["cmd"][i])),
            "tp": torch.from_numpy(d["tp"][i].astype(np.float32)),
            "path": torch.from_numpy(d["path"][i].astype(np.float32)),
            "speed": torch.tensor(speed, dtype=torch.float32),
            "tl": torch.tensor(tl),
            "v": torch.tensor(v, dtype=torch.float32),                     # ego speed (input of speed models)
            "v_known": torch.tensor(known),
            "stand_m": torch.tensor(stand if stand_known else 0.0, dtype=torch.float32),   # memory-input models
            "stand_known": torch.tensor(stand_known),
            "img_prev": torch.from_numpy(prev),                            # frame `history` s earlier (or zeros)
            "has_prev": torch.tensor(has_prev),
            "yield_tta": torch.tensor(float(d["yield_tta"][i]), dtype=torch.float32),   # NaN: no label
            **fut,
        }
