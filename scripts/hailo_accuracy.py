"""Gate 2 of docs/raspi_hailo_design.md H3 (docs/raspi.md "Hailo-8L"): KeiPilot Mc with its head quantized for the
Hailo-8L against the fp32 ONNX it was cut from, on scripts/hailo_calib.py's comparison images.

Every frame of the files: the reference is the source ONNX (keipilot_mc_drive.onnx, fp32, ONNX Runtime) on the
frame's images and the inputs kept with them (command, target point, speed, stand_m, encoded as OnnxAgent does); the
quantized run is the head's maps from one of

  --hef HEF          the Hailo-8L itself (keipilot/hailo_agent.py HailoHead; the Pi's .venv-hailo)
  --emulated NPZ     the DFC's emulator (scripts/hailo_compile.py --emulate; --context quantized or fp_optimized)
  --head_onnx        the fp32 head on ONNX Runtime (a check of the comparison itself: every difference is 0)

then the tail ONNX on those maps with the same inputs. Recorded: the maps' SNR against the fp32 head, the light
(tl_probs argmax) agreement, the target speed (decode_speed) differences, the path's per-point distances, the
yield_tta differences, overall and by renderer (KeiSim / KeiView), with the frames that differ most. The gate's
provisional bounds (GATE; the design's, to be decided again with the numbers): light agreement >= 99 %, target speed
p95 <= 0.5 m/s, path p95 <= 0.3 m. Beside the gate: how often the quantized run's readings land on the other side of
the safety layers' thresholds (stop, RedHold, YieldHold's 4 s, the light head's "none") from the fp32 run's.

  # Pi (.venv-hailo)
  .venv-hailo/bin/python scripts/hailo_accuracy.py runs/hailo/keipilot_mc_drive_split.json \\
      --compare runs/hailo/compare_keisim.npz runs/hailo/compare_keiview.npz \\
      --hef runs/hailo/keipilot_mc_drive_head.hef --json runs/hailo/h3_hailo.json
  # Linux (keisim)
  uv run scripts/hailo_accuracy.py runs/hailo/keipilot_mc_drive_split.json \\
      --compare runs/hailo/compare_keisim.npz runs/hailo/compare_keiview.npz \\
      --emulated runs/hailo/keipilot_mc_drive_head_emulated.npz --json runs/hailo/h3_emulated.json

The split json names the source, head and tail ONNX files (beside it; the source in its parent folder or beside it)
and their sha256, which are checked. torch-free.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from keipilot.hailo_agent import normalize  # noqa: E402
from keipilot.onnx_agent import decode_speed, encode_cond, encode_mem, encode_speed, file_sha256  # noqa: E402
from keisim.config import CMD_RIGHT, TL_NONE  # noqa: E402

GATE = {"tl_agree_min": 0.99, "target_speed_p95_max": 0.5, "path_p95_max": 0.3}
# the safety layers' thresholds as Mc runs them (scripts/pi_bench.py SAFETY, keipilot/safety.py): not the gate, but how
# often the quantized model's readings land on the other side of them
RED_P, YIELD_ON, NONE_P, STOP_P = 0.8, 4.0, 0.5, 0.5
TL_STATE = {0: "red", 1: "yellow", 2: "green", 3: "none"}         # scripts/hailo_calib.py's tl_state (the expert's)
OUTPUTS = ["path", "speed_probs", "tl_probs", "yield_tta"]


def session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def find(split_json, name):
    d = os.path.dirname(os.path.abspath(split_json))
    for p in (os.path.join(d, name), os.path.join(os.path.dirname(d), name)):
        if os.path.exists(p):
            return p
    raise SystemExit(f"{name} is neither beside {split_json} nor in its parent folder")


def load_sets(paths):
    """scripts/hailo_calib.py's files as one set: the frames in order, with the renderer and file of each."""
    keys = ["images", "command", "target_point", "speed", "stand_m", "tl_state", "town", "episode", "step"]
    parts = {k: [] for k in keys}
    renderer, files = [], []
    for p in paths:
        z = np.load(p)
        for k in keys:
            parts[k].append(z[k])
        n = len(z["images"])
        renderer += ["keiview" if w == "keiview" else "keisim" for w in z["weather"]]
        files += [os.path.basename(p)] * n
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["renderer"], out["file"] = np.asarray(renderer), np.asarray(files)
    return out


def tail_inputs(z, i):
    """cond, speed, stand of frame i, as OnnxAgent.feeds encodes them."""
    return {"cond": encode_cond([int(z["command"][i])], np.asarray(z["target_point"][i], np.float32)[None]),
            "speed": encode_speed([float(z["speed"][i])]), "stand": encode_mem([float(z["stand_m"][i])])}


class OnnxHeads:
    """The fp32 head on ONNX Runtime, image by image (the reference maps; with --head_onnx also the 'quantized')."""

    def __init__(self, path, threads):
        self.session = session(path, threads)

    def __call__(self, i, rgb):
        x = normalize(rgb)
        maps = [self.session.run(["proj3", "proj4"], {"x": x[k:k + 1]}) for k in range(len(x))]
        return {"proj3": np.concatenate([m[0] for m in maps]), "proj4": np.concatenate([m[1] for m in maps])}


class EmulatedHeads:
    """scripts/hailo_compile.py --emulate's maps, frame i of the files in the same order."""

    def __init__(self, path, context, n_frames):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        self.maps = {k: z[f"{context}/{k}"] for k in ("proj3", "proj4")}
        if len(self.maps["proj3"]) != n_frames:
            raise SystemExit(f"{path} has {len(self.maps['proj3'])} frames, the comparison files {n_frames}")

    def __call__(self, i, rgb):
        return {k: v[i] for k, v in self.maps.items()}


class HefHeads:
    def __init__(self, path, n_cams):
        from keipilot.hailo_agent import HailoHead
        self.head = HailoHead(path, n_cams)

    def __call__(self, i, rgb):
        return self.head.run(list(rgb))

    def close(self):
        self.head.close()


def dist(a):
    a = np.asarray(a, np.float64)
    if not a.size:
        return None
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max()),
            "mean": float(a.mean())}


def snr_db(signal, noise):
    return float(10 * np.log10(max(float(np.sum(signal)), 1e-30) / max(float(np.sum(noise)), 1e-30)))


def red_p(tl_probs, command):
    """RedHold's reading: red + yellow, + the red with a right arrow (class 4) unless the command is a right turn."""
    p = float(tl_probs[0] + tl_probs[1])
    return p + float(tl_probs[4]) if len(tl_probs) > 4 and command != CMD_RIGHT else p


def decisions(r, sel):
    """How often the quantized run lands on the other side of the safety layers' thresholds from the fp32 one."""
    out = {}
    for name, a, b in (("stop", r["stop_ref"] > STOP_P, r["stop_q"] > STOP_P),
                       ("red_hold", r["red_ref"] >= RED_P, r["red_q"] >= RED_P),
                       ("yield_on", r["tta_ref"] < YIELD_ON, r["tta_q"] < YIELD_ON),
                       ("tl_none", r["none_ref"] >= NONE_P, r["none_q"] >= NONE_P)):
        a, b = a[sel], b[sel]
        out[name] = {"ref_on": int(a.sum()), "flips": int((a != b).sum()), "agree": float((a == b).mean())}
    return out


def summarize(r, sel):
    """The metrics over the frames sel (a boolean mask) of the per-frame record r."""
    n = int(sel.sum())
    if not n:
        return {"frames": 0}
    out = {"frames": n,
           "head_snr_db": {k: snr_db(r[f"sig_{k}"][sel], r[f"noise_{k}"][sel]) for k in ("proj3", "proj4")},
           "head_snr_db_per_frame": {k: dist(10 * np.log10(r[f"sig_{k}"][sel] / np.maximum(r[f"noise_{k}"][sel],
                                                                                              1e-30)))
                                     for k in ("proj3", "proj4")},
           "tl_agree": float(r["tl_agree"][sel].mean()), "tl_disagree_frames": int((~r["tl_agree"][sel]).sum()),
           "tl_probs_abs_diff": dist(r["tl_prob_diff"][sel]),
           "target_speed_abs_diff": dist(r["ts_diff"][sel]),
           "stop_agree": float(r["stop_agree"][sel].mean()),
           "path_point_dist": dist(r["path_dist"][sel].reshape(-1)),
           "path_frame_max_dist": dist(r["path_dist"][sel].max(1)),
           "yield_tta_abs_diff": dist(r["yield_diff"][sel]),
           "safety_decisions": decisions(r, sel)}
    return out


def gate(m):
    g = {"tl_agree": m["tl_agree"] >= GATE["tl_agree_min"],
         "target_speed_p95": m["target_speed_abs_diff"]["p95"] <= GATE["target_speed_p95_max"],
         "path_p95": m["path_point_dist"]["p95"] <= GATE["path_p95_max"]}
    return {**g, "pass": all(g.values()), "bounds": GATE}


def worst(r, z, key, n=5):
    v = r[key] if r[key].ndim == 1 else r[key].max(1)
    idx = np.argsort(-v)[:n]
    return [{"frame": int(i), key: float(v[i]), "file": str(z["file"][i]), "town": int(z["town"][i]),
             "episode": int(z["episode"][i]), "step": int(z["step"][i]),
             "tl_state": TL_STATE.get(int(z["tl_state"][i]), int(z["tl_state"][i])),
             "ref_target_speed": float(r["ts_ref"][i]), "q_target_speed": float(r["ts_q"][i]),
             "ref_stop_prob": float(r["stop_ref"][i]), "q_stop_prob": float(r["stop_q"][i])} for i in idx]


def compare(z, heads, ref_head, source, tail, limit=None, log_every=64):
    """Frame by frame: the source's outputs, the fp32 head's maps, the quantized head's maps through the tail."""
    n = len(z["images"]) if limit is None else min(limit, len(z["images"]))
    r = {k: [] for k in ("sig_proj3", "noise_proj3", "sig_proj4", "noise_proj4", "tl_agree", "tl_prob_diff",
                         "ts_ref", "ts_q", "ts_diff", "stop_ref", "stop_q", "stop_agree", "path_dist", "yield_diff",
                         "tl_ref", "tl_q", "red_ref", "red_q", "tta_ref", "tta_q", "none_ref", "none_q")}
    t0 = time.time()
    for i in range(n):
        rgb = z["images"][i]                                           # (K, H, W, 3) uint8 RGB
        cond = tail_inputs(z, i)
        imgs = np.ascontiguousarray(rgb.transpose(0, 3, 1, 2), np.float32)[None]     # the source's RGB 0..255
        ref = dict(zip(OUTPUTS, source.run(OUTPUTS, {"imgs": imgs, **cond})))
        fp = ref_head(i, rgb)
        q = heads(i, rgb)
        out = dict(zip(OUTPUTS, tail.run(OUTPUTS, {"proj3": q["proj3"], "proj4": q["proj4"], **cond})))
        for k in ("proj3", "proj4"):
            a, b = fp[k].astype(np.float64), np.asarray(q[k], np.float64)
            r[f"sig_{k}"].append(float((a ** 2).sum()))
            r[f"noise_{k}"].append(float(((a - b) ** 2).sum()))
        v_ref, p_ref = decode_speed(ref["speed_probs"])
        v_q, p_q = decode_speed(out["speed_probs"])
        r["tl_ref"].append(int(ref["tl_probs"][0].argmax()))
        r["tl_q"].append(int(out["tl_probs"][0].argmax()))
        r["tl_agree"].append(r["tl_ref"][-1] == r["tl_q"][-1])
        r["tl_prob_diff"].append(float(np.abs(ref["tl_probs"][0] - out["tl_probs"][0]).max()))
        r["ts_ref"].append(float(v_ref[0]))
        r["ts_q"].append(float(v_q[0]))
        r["ts_diff"].append(abs(float(v_ref[0]) - float(v_q[0])))
        r["stop_ref"].append(float(p_ref[0, 0]))
        r["stop_q"].append(float(p_q[0, 0]))
        r["stop_agree"].append((p_ref[0, 0] > 0.5) == (p_q[0, 0] > 0.5))
        r["path_dist"].append(np.linalg.norm(ref["path"][0] - out["path"][0], axis=-1))
        r["yield_diff"].append(abs(float(ref["yield_tta"][0]) - float(out["yield_tta"][0])))
        cmd = int(z["command"][i])
        r["red_ref"].append(red_p(ref["tl_probs"][0], cmd))
        r["red_q"].append(red_p(out["tl_probs"][0], cmd))
        r["tta_ref"].append(float(ref["yield_tta"][0]))
        r["tta_q"].append(float(out["yield_tta"][0]))
        r["none_ref"].append(float(ref["tl_probs"][0][TL_NONE]))
        r["none_q"].append(float(out["tl_probs"][0][TL_NONE]))
        if log_every and (i + 1) % log_every == 0:
            print(f"{i + 1}/{n} frames, {time.time() - t0:.0f} s", flush=True)
    return {k: np.asarray(v) for k, v in r.items()}


def report(r, z, n):
    zz = {k: v[:n] for k, v in z.items()}
    everything = np.ones(n, bool)
    res = {"all": summarize(r, everything)}
    res["all"]["gate"] = gate(res["all"])
    for name in ("keisim", "keiview"):
        res[name] = summarize(r, zz["renderer"] == name)
    res["tl_agree_by_expert_state"] = {}
    for s, name in TL_STATE.items():
        m = zz["tl_state"] == s
        res["tl_agree_by_expert_state"][name] = {"frames": int(m.sum()),
                                                 "agree": float(r["tl_agree"][m].mean()) if m.any() else None}
    res["tl_ref_classes"] = {int(c): int((r["tl_ref"] == c).sum()) for c in np.unique(r["tl_ref"])}
    res["tl_confusion"] = [{"ref": int(a), "q": int(b), "frames": int(((r["tl_ref"] == a) & (r["tl_q"] == b)).sum())}
                           for a in np.unique(r["tl_ref"]) for b in np.unique(r["tl_q"])
                           if a != b and ((r["tl_ref"] == a) & (r["tl_q"] == b)).any()]
    res["worst"] = {"path": worst(r, zz, "path_dist"), "target_speed": worst(r, zz, "ts_diff")}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("split_json", help="scripts/hailo_split.py's <name>_split.json")
    ap.add_argument("--compare", nargs="+", required=True, help="scripts/hailo_calib.py's comparison .npz files")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hef", help="the head on the Hailo-8L (scripts/hailo_compile.py's HEF)")
    src.add_argument("--emulated", help="scripts/hailo_compile.py --emulate's npz")
    src.add_argument("--head_onnx", action="store_true", help="the fp32 head (the comparison's own check)")
    ap.add_argument("--context", default="quantized", choices=["quantized", "fp_optimized"],
                    help="--emulated: which of the emulator's runs")
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime's threads")
    ap.add_argument("--limit", type=int, help="only the first frames")
    ap.add_argument("--json", help="write the results (JSON)")
    ap.add_argument("--frames", help="write the per-frame record (npz)")
    args = ap.parse_args()

    with open(args.split_json) as f:
        meta = json.load(f)
    paths = {k: find(args.split_json, meta[f]) for k, f in (("source", "source"), ("head", "head_file"),
                                                             ("tail", "tail_file"))}
    for k, sk in (("source", "source_sha256"), ("head", "head_sha256"), ("tail", "tail_sha256")):
        if file_sha256(paths[k]) != meta[sk]:
            raise SystemExit(f"{paths[k]} is not the file {args.split_json} describes (sha256)")
    z = load_sets(args.compare)
    n = len(z["images"]) if args.limit is None else min(args.limit, len(z["images"]))
    source, tail = session(paths["source"], args.threads), session(paths["tail"], args.threads)
    ref_head = OnnxHeads(paths["head"], args.threads)
    info = {"split_json": os.path.basename(args.split_json), "source": meta["source"],
            "source_sha256": meta["source_sha256"], "tail_sha256": meta["tail_sha256"],
            "head_sha256": meta["head_sha256"], "threads": args.threads,
            "compare": [{"file": os.path.basename(p), "sha256": file_sha256(p)} for p in args.compare], "frames": n}
    if args.hef:
        heads = HefHeads(args.hef, meta["n_cams"])
        info["heads"] = {"kind": "hef", "hef": os.path.basename(args.hef), "hef_sha256": file_sha256(args.hef)}
    elif args.emulated:
        heads = EmulatedHeads(args.emulated, args.context, len(z["images"]))
        info["heads"] = {"kind": "emulated", "context": args.context, "file": os.path.basename(args.emulated),
                         **heads.meta}
    else:
        heads = ref_head
        info["heads"] = {"kind": "head_onnx"}
    t0 = time.time()
    try:
        r = compare(z, heads, ref_head, source, tail, args.limit)
    finally:
        if hasattr(heads, "close"):
            heads.close()
    info["seconds"] = round(time.time() - t0, 1)
    res = {**info, **report(r, z, n)}
    a, g = res["all"], res["all"]["gate"]
    print(f"{info['heads']['kind']}: {n} frames, head SNR {a['head_snr_db']['proj3']:.1f} / "
          f"{a['head_snr_db']['proj4']:.1f} dB, light agree {a['tl_agree']:.4f}, target speed p95 "
          f"{a['target_speed_abs_diff']['p95']:.3f} m/s (max {a['target_speed_abs_diff']['max']:.3f}), path p95 "
          f"{a['path_point_dist']['p95']:.3f} m (max {a['path_point_dist']['max']:.3f}), yield_tta p95 "
          f"{a['yield_tta_abs_diff']['p95']:.3f} -> gate {'PASS' if g['pass'] else 'FAIL'} "
          f"{ {k: g[k] for k in ('tl_agree', 'target_speed_p95', 'path_p95')} }")
    print("  safety thresholds crossed (fp32 on -> flips): " + ", ".join(
        f"{k} {v['ref_on']} -> {v['flips']}" for k, v in a["safety_decisions"].items()))
    for name in ("keisim", "keiview"):
        m = res[name]
        if m["frames"]:
            print(f"  {name}: {m['frames']} frames, SNR {m['head_snr_db']['proj3']:.1f} / "
                  f"{m['head_snr_db']['proj4']:.1f} dB, light {m['tl_agree']:.4f}, speed p95 "
                  f"{m['target_speed_abs_diff']['p95']:.3f}, path p95 {m['path_point_dist']['p95']:.3f}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
        print(f"saved {args.json}")
    if args.frames:
        np.savez_compressed(args.frames, **r, renderer=z["renderer"][:n], source_file=z["file"][:n],
                            town=z["town"][:n],
                            episode=z["episode"][:n], step=z["step"][:n], tl_state=z["tl_state"][:n])
        print(f"saved {args.frames}")


if __name__ == "__main__":
    main()
