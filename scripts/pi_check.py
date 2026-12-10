#!/usr/bin/env python3
"""Check the LAN link to a Raspberry Pi's scripts/pi_server.py from the PC (docs/raspi.md M3).

  uv run scripts/pi_check.py --remote tcp://192.168.50.2:5555 --onnx runs/keipilot.onnx

1. hello: the Pi's model, threads, onnxruntime, and whether its code (keipilot/remote.CODE_FILES) and model file are
   this PC's (--onnx).
2. One observation (--input, a scripts/pi_bench.py --save_input file; default runs/raspi/m2/obs.npz, else noise) through
   the Pi and through OnnxAgent here, no safety layers: the largest differences of path, target_speed, the probabilities
   and the action.
3. Round trips: --n acts on that observation (the Pi's parts, the round trip, the network: the round trip less the
   Pi's total) and --n hellos (the link with no inference), median / p95 / max in ms. --json saves them.

A Pi on the Hailo-8L (scripts/pi_server.py --hailo; docs/raspi.md "Hailo-8L", H4): hello's backend and the HEF's, the
tail's and the source's sha256; --onnx is then the source ONNX (keipilot_mc_drive.onnx, checked against
source_sha256), and 2. gives the quantized model's differences from it, with no pass mark (H3 has the distributions);
3. has the head and the tail apart.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keipilot.remote import PORT, RemoteAgent, RemoteError, code_sha256  # noqa: E402

DEFAULT_INPUT = "runs/raspi/m2/obs.npz"


def st(v):
    a = np.asarray(v, float)
    return {"median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "max": round(float(a.max()), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--remote", default=f"tcp://192.168.50.2:{PORT}")
    ap.add_argument("--onnx", default=None, help="this PC's copy of the Pi's model: compare its hash and outputs")
    ap.add_argument("--input", default=None, help=f"a pi_bench.py --save_input file (default {DEFAULT_INPUT})")
    ap.add_argument("--n", type=int, default=50, help="round trips of each kind")
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    from scripts.pi_bench import load_input, noise_input

    print(f"1. hello {args.remote}")
    t0 = time.perf_counter()
    try:
        r = RemoteAgent(args.remote, timeout=args.timeout)          # hello and configure (no safety layers)
    except RemoteError as ex:
        sys.exit(f"   {ex}")
    info = r.info
    print(f"   {info['model']} on {info['host']}: {info['n_cams']} camera(s), threads {info['threads']}, "
          f"onnxruntime {info['onnxruntime']} {info['providers']}  ({(time.perf_counter() - t0) * 1e3:.0f} ms to connect)")
    hailo = "source_sha256" in info
    if hailo:
        print(f"   backend {info.get('backend')} (HailoRT {info.get('hailort')}): HEF {info['hef']} "
              f"{str(info['hef_sha256'])[:12]}, tail {info['tail']} {info['tail_sha256'][:12]}, source "
              f"{info['source']} {info['source_sha256'][:12]}")
    code_ok = info.get("code") == code_sha256()
    print(f"   code {info.get('code')} (here {code_sha256()}): {'same' if code_ok else 'DIFFERENT'}")
    out = {"remote": args.remote, "info": info, "code_same": code_ok}
    local = None
    if args.onnx:
        from keipilot.onnx_agent import OnnxAgent, file_sha256
        key = "source_sha256" if hailo else "sha256"
        same = file_sha256(args.onnx) == info[key]
        print(f"   model file {args.onnx}: {'same' if same else 'DIFFERENT'} sha256"
              + (" as the source the Pi's head and tail were cut from" if hailo else ""))
        out["model_same"] = same
        if same:
            local = OnnxAgent(args.onnx, threads=None)

    path = args.input or (DEFAULT_INPUT if os.path.exists(DEFAULT_INPUT) else None)
    x, cmd, tp, v, route, gd = (load_input(path, r.model.n_cams) if path
                                else noise_input(r.model.n_cams, r.model.image_hw))
    print(f"2. one observation ({path or 'noise'})")
    r.reset("pi_check")
    seg = "seg" in info["outputs"]          # a driving-only file (scripts/onnx_drive_only.py) has none
    action, p = r.act(x, cmd, tp, v, 0.1, route=route, goal_d=gd, with_seg=seg)
    print(f"   the Pi: action {np.round(action, 4).tolist()}, target_speed {p['target_speed']:.3f} m/s, tl {p['tl']}, "
          f"seg {p['seg'].shape if seg else 'none'}")
    if local is not None:
        la, lp = local.act(x, cmd, tp, v, 0.1, route=route, goal_d=gd, with_seg=seg)
        d = {"path_m": float(np.abs(p["path"] - lp["path"]).max()),
             "target_speed": abs(p["target_speed"] - lp["target_speed"]),
             "speed_probs": float(np.abs(p["speed_probs"] - lp["speed_probs"]).max()),
             "tl_probs": float(np.abs(p["tl_probs"] - lp["tl_probs"]).max()),
             "action": float(np.abs(action - la).max())}
        if seg:
            d["seg_cells"] = float((p["seg"] != lp["seg"]).mean())
        if "yield_tta" in p:
            d["yield_tta"] = abs(p["yield_tta"] - lp["yield_tta"])
        print("   vs this PC" + (" (fp32; the Hailo's is quantized: no pass mark)" if hailo else "") + ": "
              + ", ".join(f"{k} {val:.3g}" for k, val in d.items()) + f"  (path {d['path_m'] * 1000:.4f} mm)")
        out["diff"] = d

    print(f"3. {args.n} acts and {args.n} hellos")
    r.reset("pi_check")
    for _ in range(3):                              # warm-up
        r.act(x, cmd, tp, v, 0.1, route=route, goal_d=gd)
    r.reset("pi_check")
    for _ in range(args.n):
        r.act(x, cmd, tp, v, 0.1, route=route, goal_d=gd)
    t = r.timing_summary()
    hello_ms = []
    for _ in range(args.n):
        hello_ms.append(r._call({"op": "hello"})[2] * 1e3)
    t["hello_rtt"] = st(hello_ms)
    nbytes = sum(int(np.asarray(im).nbytes) for im in (x if isinstance(x, list) else [x]))
    for k in ("prep", "rtt", "pi_total", "pi_infer", "pi_head", "pi_tail", "net", "hello_rtt"):
        if k not in t:
            continue
        print(f"   {k:10s} median {t[k]['median']:7.2f}  p95 {t[k]['p95']:7.2f}  max {t[k]['max']:7.2f} ms")
    print(f"   {nbytes} bytes of images a step; the Pi's health {t['health']}")
    out["timing"], out["image_bytes"] = t, nbytes
    r.close()
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"saved {args.json}")


if __name__ == "__main__":
    main()
