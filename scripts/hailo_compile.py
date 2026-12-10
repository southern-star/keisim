"""scripts/hailo_split.py's head -> a Hailo-8L HEF with the Dataflow Compiler (docs/raspi_hailo_design.md H2;
docs/raspi.md "Hailo-8L"). Runs in the DFC's own environment on an x86-64 Linux machine (not keisim's: Python 3.10,
TensorFlow):

  parse     the head ONNX (x -> /proj3/Conv, /proj4/Conv) to a HAR
  optimize  the graph's normalization put back in front (the split json's normalization_255, so that the Hailo takes
            the RGB uint8 image), 8-bit quantization calibrated on scripts/hailo_calib.py's images (both cameras'
            images of every frame, one image each), at the DFC's default optimization level unless --opt_level
  compile   for hailo8l -> the HEF

  CUDA_VISIBLE_DEVICES=0 ../hailo_dfc/.venv/bin/python scripts/hailo_compile.py \
      runs/hailo/keipilot_mc_drive_split.json --calib runs/hailo/calib_keisim.npz runs/hailo/calib_keiview.npz

CUDA_VISIBLE_DEVICES: the DFC takes only a GPU using at most 5 % of its memory, else falls back to the CPU and to
optimization level 0 with a warning (a GPU that drives a display is often over that); naming it skips that choice.

Writes beside the split json: <name>_head.hef, <name>_head_{parsed,quantized,compiled}.har and
<name>_head_compile.json (the DFC's version, the inputs' sha256, the model script, the calibration set, the HEF's
outputs and the times). No keisim imports: the DFC's environment has neither keisim's packages nor needs them.

--emulate (H3): the quantized model in the DFC's emulator (SDK_QUANTIZED; with --emulate_fp also SDK_FP_OPTIMIZED,
the model as the DFC changed it, in floating point) on every camera image of scripts/hailo_calib.py's comparison
files -> <name>_head_emulated.npz, the maps as scripts/hailo_accuracy.py --emulated reads them. --emulate_only takes
an earlier run's <name>_head_quantized.har instead of parsing, optimizing and compiling again:

  CUDA_VISIBLE_DEVICES=0 ../hailo_dfc/.venv/bin/python scripts/hailo_compile.py \
      runs/hailo/keipilot_mc_drive_split.json --emulate_only --emulate runs/hailo/compare_keisim.npz \
      runs/hailo/compare_keiview.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

END_NODES = ["/proj3/Conv", "/proj4/Conv"]
HW_ARCH = "hailo8l"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def calib_images(paths, limit=None, seed=0):
    """Every camera image of scripts/hailo_calib.py's files as one set (N*K, H, W, 3) float32 RGB 0..255 (the
    normalization is the model's first layer), shuffled, with what each file gave. Shuffled because the DFC takes
    the set's first images, not a draw: the statistics (the activations' ranges) of the first calibset_size (64), the
    fine-tuning of the first dataset_size (1,024); unshuffled, those would be the first file's first episode."""
    sets, info = [], []
    for p in paths:
        z = np.load(p)
        im = z["images"]                                        # (N, K, H, W, 3) uint8 RGB
        sets.append(im.reshape(-1, *im.shape[2:]))
        info.append({"file": os.path.basename(p), "sha256": sha256(p), "frames": int(im.shape[0]),
                     "images": int(im.shape[0] * im.shape[1])})
    x = np.concatenate(sets)
    x = x[np.random.default_rng(seed).permutation(len(x))[:limit]]
    return x.astype(np.float32), info


def model_script(meta, opt_level=None, compiler_max=False):
    n = meta["normalization_255"]
    lines = [f"normalization1 = normalization({[round(v, 6) for v in n['mean']]}, {[round(v, 6) for v in n['std']]})"]
    if opt_level is not None:
        lines.append(f"model_optimization_flavor(optimization_level={int(opt_level)})")
    if compiler_max:
        lines.append("performance_param(compiler_optimization_level=max)")
    return "\n".join(lines) + "\n"


CONTEXTS = {"quantized": "SDK_QUANTIZED", "fp_optimized": "SDK_FP_OPTIMIZED"}


def emulate(runner, paths, contexts, batch_size=16):
    """The head in the DFC's emulator on every camera image of the files, in their order -> {context: {"proj3":
    (N,K,C,h,w), "proj4": ...}} float32, NCHW as the tail takes them (the emulator gives (h,w,C) maps)."""
    from hailo_sdk_client import InferenceContext
    x = np.concatenate([np.load(p)["images"] for p in paths])     # (N, K, H, W, 3) uint8 RGB
    n, k = x.shape[:2]
    flat = x.reshape(-1, *x.shape[2:]).astype(np.float32)         # RGB 0..255: the normalization is the first layer
    out = {}
    for name in contexts:
        with runner.infer_context(getattr(InferenceContext, CONTEXTS[name])) as ctx:
            res = runner.infer(ctx, flat, batch_size=batch_size)
        # proj3 the larger map (stride 16), proj4 the smaller (stride 32), whatever the order the emulator keeps
        maps = sorted(res, key=lambda a: -a.shape[1] * a.shape[2])
        out[name] = {key: np.ascontiguousarray(m.reshape(n, k, *m.shape[1:]).transpose(0, 1, 4, 2, 3), np.float32)
                     for key, m in zip(("proj3", "proj4"), maps)}
    return out


def save_emulated(out_path, maps, paths, har_path, meta, seconds):
    arrays = {f"{c}/{key}": v for c, d in maps.items() for key, v in d.items()}
    info = {"har": os.path.basename(har_path), "har_sha256": sha256(har_path), "head_sha256": meta["head_sha256"],
            "source_sha256": meta["source_sha256"], "contexts": list(maps), "seconds": round(seconds, 1),
            "files": [{"file": os.path.basename(p), "sha256": sha256(p)} for p in paths]}
    np.savez(out_path, **arrays, meta=json.dumps(info))
    print(f"{out_path}: {', '.join(f'{k} {v.shape}' for k, v in arrays.items())}, {seconds:.0f} s", flush=True)


def outputs_of(runner):
    """The HN's output layers with the ONNX nodes they came from and their shapes."""
    hn = runner.get_hn_dict()
    out = {}
    for name in hn.get("net_params", {}).get("output_layers_order", []):
        layer = hn["layers"].get(name, {})
        out[name] = {"original_names": layer.get("original_names"), "output_shapes": layer.get("output_shapes")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split_json", help="scripts/hailo_split.py's <name>_split.json (the head ONNX beside it)")
    ap.add_argument("--calib", nargs="+", help="scripts/hailo_calib.py's .npz files (the calibration set)")
    ap.add_argument("--calib_limit", type=int, default=None, help="use at most this many images (the first after the "
                    "shuffle)")
    ap.add_argument("--calib_seed", type=int, default=0, help="the calibration set's shuffle")
    ap.add_argument("--opt_level", type=int, default=None, help="the DFC's optimization level (default: its own)")
    ap.add_argument("--compiler_max", action="store_true", help="performance_param(compiler_optimization_level=max)")
    ap.add_argument("--out_tag", default="", help="appended to the output names (e.g. _o3)")
    ap.add_argument("--emulate", nargs="+", help="scripts/hailo_calib.py's comparison .npz files: the quantized "
                    "model's maps on them (the DFC's emulator) -> <name>_head_emulated.npz")
    ap.add_argument("--emulate_fp", action="store_true", help="with --emulate: SDK_FP_OPTIMIZED as well")
    ap.add_argument("--emulate_only", action="store_true", help="with --emulate: an earlier run's quantized HAR, "
                    "no parsing, optimizing or compiling")
    args = ap.parse_args()
    if args.emulate_only and not args.emulate:
        ap.error("--emulate_only needs --emulate")
    if not args.emulate_only and not args.calib:
        ap.error("give --calib (or --emulate_only --emulate)")

    from hailo_sdk_client import ClientRunner
    from hailo_sdk_client import __version__ as dfc_version

    with open(args.split_json) as f:
        meta = json.load(f)
    d = os.path.dirname(os.path.abspath(args.split_json))
    onnx_path = os.path.join(d, meta["head_file"])
    if sha256(onnx_path) != meta["head_sha256"]:
        raise SystemExit(f"{onnx_path} is not the head the json describes (sha256)")
    stem = os.path.splitext(meta["head_file"])[0] + args.out_tag
    path = {k: os.path.join(d, f"{stem}{s}") for k, s in (("parsed", "_parsed.har"), ("quantized", "_quantized.har"),
                                                           ("compiled", "_compiled.har"), ("hef", ".hef"),
                                                           ("json", "_compile.json"), ("emulated", "_emulated.npz"))}
    contexts = ["quantized"] + (["fp_optimized"] if args.emulate_fp else [])
    if args.emulate_only:
        runner = ClientRunner(har=path["quantized"])
        t0 = time.time()
        maps = emulate(runner, args.emulate, contexts)
        save_emulated(path["emulated"], maps, args.emulate, path["quantized"], meta, time.time() - t0)
        return

    record = {"dfc": dfc_version, "hw_arch": HW_ARCH, "split_json": os.path.basename(args.split_json),
              "source_sha256": meta["source_sha256"], "head_onnx": meta["head_file"],
              "head_sha256": meta["head_sha256"],
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "seconds": {}}

    t0 = time.time()
    runner = ClientRunner(hw_arch=HW_ARCH)
    c, h, w = meta["head_input"]["shape"][1:]
    runner.translate_onnx_model(onnx_path, "keipilot_head", start_node_names=["/stem/stem.0/Conv"],
                                end_node_names=END_NODES, net_input_shapes={"/stem/stem.0/Conv": [1, c, h, w]})
    runner.save_har(path["parsed"])
    record["seconds"]["parse"] = round(time.time() - t0, 1)

    t0 = time.time()
    script = model_script(meta, args.opt_level, args.compiler_max)
    runner.load_model_script(script)
    calib, record["calib"] = calib_images(args.calib, args.calib_limit, args.calib_seed)
    record["calib_images"], record["calib_seed"] = len(calib), args.calib_seed
    print(f"calibration: {len(calib)} images {calib.shape[1:]} from {[c_['file'] for c_ in record['calib']]}",
          flush=True)
    runner.optimize(calib)
    runner.save_har(path["quantized"])
    record["seconds"]["optimize"] = round(time.time() - t0, 1)
    record["model_script"] = script
    if args.emulate:
        t0 = time.time()
        maps = emulate(runner, args.emulate, contexts)
        save_emulated(path["emulated"], maps, args.emulate, path["quantized"], meta, time.time() - t0)
        record["seconds"]["emulate"] = round(time.time() - t0, 1)
        del maps

    t0 = time.time()
    hef = runner.compile()
    with open(path["hef"], "wb") as f:
        f.write(hef)
    runner.save_har(path["compiled"])
    record["seconds"]["compile"] = round(time.time() - t0, 1)
    record["hef"] = os.path.basename(path["hef"])
    record["hef_sha256"] = sha256(path["hef"])
    record["hef_outputs"] = outputs_of(runner)
    with open(path["json"], "w") as f:
        json.dump(record, f, indent=1)
    print(f"{path['hef']}: {record['hef_sha256'][:12]}, {os.path.getsize(path['hef']) / 1e6:.1f} MB, "
          f"seconds {record['seconds']}")
    print(f"outputs: {json.dumps(record['hef_outputs'])}")


if __name__ == "__main__":
    main()
