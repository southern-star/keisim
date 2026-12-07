#!/usr/bin/env python3
"""Bytes per frame that train.py keeps in memory and hands to every DataLoader worker, with and without --mmap.

Loads the shards with keipilot.data.load_shards (as train.py, single-frame model: with_prev=False) and pickles a
DrivingDataset over all frames: with the spawn start method (macOS default) every worker gets such a copy.

Usage: uv run python bench/dataset_bytes.py DATA_DIR OUT.json
"""
import json
import pickle
import sys

import numpy as np

import common  # noqa: F401
from keipilot.data import DrivingDataset, load_shards

res = {}
for mm in (False, True):
    data, files = load_shards([sys.argv[1]], with_prev=False, mmap=mm)
    n = len(data["cmd"])
    arrays = sum(v.nbytes for v in data.values() if isinstance(v, np.ndarray))
    pick = len(pickle.dumps(DrivingDataset(data, np.arange(n), train=True, tl_visible=True), protocol=5))
    res["mmap" if mm else "in_memory"] = {"frames": n, "arrays_mb": arrays / 2**20, "kb_per_frame": arrays / n / 1024,
                                          "pickled_mb": pick / 2**20, "pickled_kb_per_frame": pick / n / 1024}
    print(("--mmap" if mm else "in memory"), json.dumps(res["mmap" if mm else "in_memory"]), flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
