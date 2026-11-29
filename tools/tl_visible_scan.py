"""Round 15, step 0: how many light labels change with the visible-only rule (keipilot.data.visible_tl)?

For every frame of the data sets given (every shard), the expert's light (tl 0-2) is checked against the stored
segmentation of every camera, as DrivingDataset(tl_visible=True) does in training. Per set: frames, frames with a
light ahead, those whose lamp no camera shows (their label becomes "none"), and of those the ones standing within
3 m of the stop line (lt_d). Also per renderer (meta.json) and in total.

  python tools/tl_visible_scan.py data/mc_* --workers 8 --out runs/mc_work/tl_visible_scan.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from keipilot.data import visible_tl  # noqa: E402


def scan_shard(path):
    z = np.load(path)
    keys = ["seg"] + sorted(k for k in z.files if k.startswith("seg_c") and not k.endswith("_off"))
    offs = {k: z[k + "_off"] for k in keys}
    data = {k: z[k] for k in keys}
    tl, lt_d, v = z["tl"], z["lt_d"] if "lt_d" in z.files else None, z["v"]
    arrow = z["arrow"] if "arrow" in z.files else np.zeros(len(tl), bool)
    c = Counter()
    for i in range(len(tl)):
        c["frames"] += 1
        t = int(tl[i])
        if t == 3:
            continue
        c["light"] += 1
        segs = [cv2.imdecode(data[k][offs[k][i]:offs[k][i + 1]], cv2.IMREAD_UNCHANGED) for k in keys]
        new = visible_tl(t, arrow[i], segs)
        c[f"to_{new}"] += 1
        if new == 3:
            c["unseen"] += 1
            if lt_d is not None and np.isfinite(lt_d[i]) and lt_d[i] < 3.0 and v[i] < 0.1:
                c["unseen_at_line"] += 1
    return os.path.dirname(path), dict(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = [f for d in args.dirs for f in sorted(glob.glob(os.path.join(d, "*.npz")))]
    per = {}
    with Pool(args.workers) as pool:
        for d, c in pool.imap_unordered(scan_shard, files, chunksize=2):
            per.setdefault(d, Counter()).update(c)
    out, tot, by_r = {}, Counter(), {}
    for d in sorted(per):
        try:
            meta = json.load(open(os.path.join(d, "meta.json")))
        except OSError:
            meta = {}
        r = meta.get("renderer", "keisim")
        c = per[d]
        tot.update(c)
        by_r.setdefault(r, Counter()).update(c)
        out[os.path.basename(d)] = {"renderer": r, **c}
        print(f"{os.path.basename(d):32} {r:7} frames {c['frames']:7} light {c['light']:7} "
              f"unseen {c['unseen']:6} ({100 * c['unseen'] / max(c['light'], 1):5.1f} %)  at the line {c['unseen_at_line']}")
    for r, c in sorted(by_r.items()):
        print(f"== {r}: frames {c['frames']}, light {c['light']}, unseen {c['unseen']} "
              f"({100 * c['unseen'] / max(c['light'], 1):.1f} % of light frames, "
              f"{100 * c['unseen'] / max(c['frames'], 1):.1f} % of all), arrow {c['to_4']}")
    print(f"== total: frames {tot['frames']}, light {tot['light']}, unseen {tot['unseen']} "
          f"({100 * tot['unseen'] / max(tot['light'], 1):.1f} %)")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"sets": out, "renderers": {r: dict(c) for r, c in by_r.items()}, "total": dict(tot)}, f, indent=1)


if __name__ == "__main__":
    main()
