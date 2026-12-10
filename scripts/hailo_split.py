"""KeiPilot Mc's driving-only ONNX cut in two at its convolutions, for the Raspberry Pi's Hailo-8L
(docs/raspi_hailo_design.md H1; docs/raspi.md "Hailo-8L"):

  <name>_head.onnx  one camera image, normalised (the stem conv's input) (1,3,H,W) -> proj3 (1,C,H/16,W/16),
                    proj4 (1,C,H/32,W/32). Conv / Relu / MaxPool / Add only, fp32 weights (the file keeps its weights
                    in fp16 behind Cast nodes; folded, the same values). The graph's preprocessing (/255, mean, std)
                    is left out: the DFC's model script puts it back as its normalization (the json's
                    normalization_255), so that the Hailo takes the RGB uint8 image. Compiled for one image; the Pi
                    runs the rig's K images through it as a batch of K, in the rig's order.
  <name>_tail.onnx  proj3 (K,C,..), proj4 (K,C,..) of the rig's K images in its order, cond, speed, stand -> path,
                    speed_probs, tl_probs, yield_tta (the cameras' position embeddings, the decoder, the heads) for a
                    batch of 1: the shapes the graph computes at run time from Shape nodes folded to constants, so
                    that it takes no image.
  <name>_split.json the source and its sha256, the files' sha256, the cut tensors, the shapes, mean and std, and the
                    check below.

The files are written only if head (image by image) then tail gives the source's outputs on ONNX Runtime within
--tol, on the observation of scripts/pi_bench.py --save_input (--obs) and --n_random seeded inputs:

  uv run --with onnx scripts/hailo_split.py runs/keipilot_mc_drive.onnx --out_dir runs/hailo
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keipilot.onnx_agent import bgr_to_input, encode_cond, encode_mem, encode_speed, file_sha256  # noqa: E402
from keipilot.safety import STAND_CAP  # noqa: E402

STEM_IN = "/Div_1_output_0"            # the stem conv's input: the normalised images (B*K,3,H,W)
CUTS = {"proj3": "/proj3/Conv_output_0", "proj4": "/proj4/Conv_output_0"}
HEAD_IN = "x"
HEAD_OPS = {"Conv", "Relu", "MaxPool", "Add"}
COND_INPUTS = ("cond", "speed", "stand")
MEAN, STD = "m.mean", "m.std"


# ---------------------------------------------------------------------------------------------------- graph pieces
def walk_back(g, outputs, stop):
    """The nodes (in the graph's order) that make `outputs` from the tensors `stop`, and the tensors they read that
    none of them makes (initializers, graph inputs, `stop`)."""
    made_by = {o: i for i, n in enumerate(g.node) for o in n.output}
    need, keep = list(outputs), set()
    while need:
        t = need.pop()
        if not t or t in stop or t not in made_by or made_by[t] in keep:
            continue
        i = made_by[t]
        n = g.node[i]
        if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in n.attribute):
            raise SystemExit(f"{n.name}: subgraphs (If / Loop) are not handled")
        keep.add(i)
        need.extend(n.input)
    nodes = [g.node[i] for i in sorted(keep)]
    made = {o for n in nodes for o in n.output}
    return nodes, {t for n in nodes for t in n.input if t and t not in made}


def shape_derived(g):
    """Tensors computed from shapes (Shape nodes) and constants alone, a shape among them: fixed once the inputs'
    shapes are (the source's are all fixed). Constants alone (a Cast of an fp16 weight) are not counted."""
    const = {t.name for t in g.initializer}
    derived = set()
    for n in g.node:                                    # topological order
        ins = [t for t in n.input if t]
        if n.op_type == "Shape":
            derived.update(n.output)
        elif n.op_type == "Constant" or (ins and all(t in const for t in ins)):
            const.update(n.output)
        elif ins and all(t in const or t in derived for t in ins):
            derived.update(n.output)
    return derived


def tensor_types(model):
    """Every tensor's TypeProto (shape inference on the source)."""
    m = shape_inference.infer_shapes(model)
    return {v.name: v.type for v in [*m.graph.input, *m.graph.value_info, *m.graph.output]}


def evaluate(model, names, feeds):
    """The source's tensors `names` on `feeds` (ONNX Runtime, the names made graph outputs)."""
    import onnxruntime as ort
    m = onnx.ModelProto()
    m.CopyFrom(model)
    types = tensor_types(model)
    for t in names:
        if t not in types:
            raise SystemExit(f"{t}: no type from shape inference, cannot evaluate it")
        m.graph.output.append(helper.make_value_info(t, types[t]))
    s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    return dict(zip(names, s.run(list(names), feeds)))


def renamed(nodes, mapping):
    """Copies of `nodes` with their tensors renamed by `mapping`."""
    out = []
    for n in nodes:
        c = onnx.NodeProto()
        c.CopyFrom(n)
        for i, t in enumerate(c.input):
            c.input[i] = mapping.get(t, t)
        for i, t in enumerate(c.output):
            c.output[i] = mapping.get(t, t)
        out.append(c)
    return out


def fold_casts(nodes, inits):
    """Cast nodes that read an initializer -> an initializer of what they make (the same values in the target type).
    Returns the other nodes; `inits` (name -> array) gains the folded ones."""
    rest = []
    for n in nodes:
        if n.op_type == "Cast" and n.input[0] in inits:
            to = helper.get_attribute_value(next(a for a in n.attribute if a.name == "to"))
            inits[n.output[0]] = inits[n.input[0]].astype(helper.tensor_dtype_to_np_dtype(to))
        else:
            rest.append(n)
    return rest


def build(src, name, nodes, inputs, outputs, arrays):
    """A model of `nodes` with the initializers they read from `arrays`, checked, shapes inferred."""
    read = {t for n in nodes for t in n.input}
    inits = [numpy_helper.from_array(a, k) for k, a in arrays.items() if k in read]
    g = helper.make_graph(nodes, name, inputs, outputs, initializer=inits)
    m = helper.make_model(g, opset_imports=list(src.opset_import), ir_version=src.ir_version,
                          producer_name="keisim scripts/hailo_split.py")
    m = shape_inference.infer_shapes(m, strict_mode=True)
    onnx.checker.check_model(m, full_check=True)
    return m


def dims(t):
    return [d.dim_value for d in t.tensor_type.shape.dim]


# ---------------------------------------------------------------------------------------------------- the split
def split(src, feeds):
    """(head, tail, info) from the source model. feeds: one input of the source (to evaluate the folded shapes)."""
    g = src.graph
    arrays = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    types = tensor_types(src)
    for t in [STEM_IN, *CUTS.values(), *COND_INPUTS]:
        if t not in types:
            raise SystemExit(f"{t} is not in the graph: not a KeiPilot Mc drive file of scripts/export_onnx.py?")
    # the cuts' shapes come from Reshape nodes whose shapes are computed at run time: read them off a run
    probe = evaluate(src, [STEM_IN, *CUTS.values()], feeds)
    n_img, ch, h, w = probe[STEM_IN].shape
    cut = {k_: list(probe[v].shape) for k_, v in CUTS.items()}
    k = dims(types["imgs"])[1]
    if n_img != k:
        raise SystemExit(f"the stem takes {n_img} images, the rig {k}: only a batch of 1 is handled")

    # head: the stem's input -> proj3, proj4, one image
    nodes, _ = walk_back(g, list(CUTS.values()), {STEM_IN})
    head_arrays = dict(arrays)
    n_casts = len(nodes)
    nodes = fold_casts(nodes, head_arrays)
    n_casts -= len(nodes)
    ops = {n.op_type for n in nodes}
    if not ops <= HEAD_OPS:
        raise SystemExit(f"the head has {sorted(ops - HEAD_OPS)} besides {sorted(HEAD_OPS)}")
    names = {STEM_IN: HEAD_IN, **{v: k_ for k_, v in CUTS.items()}}
    head = build(src, "keipilot_head", renamed(nodes, names),
                 [helper.make_tensor_value_info(HEAD_IN, TensorProto.FLOAT, [1, ch, h, w])],
                 [helper.make_tensor_value_info(k_, TensorProto.FLOAT, [1, *cut[k_][1:]]) for k_ in CUTS],
                 head_arrays)

    # tail: proj3, proj4 of the K images and the conditions -> the outputs; the shapes computed at run time folded
    derived = shape_derived(g)
    outs = [o.name for o in g.output]
    nodes, reads = walk_back(g, outs, set(CUTS.values()) | set(COND_INPUTS) | derived)
    folded = sorted(reads & derived)
    stray = reads - derived - set(CUTS.values()) - set(COND_INPUTS) - set(arrays)
    if stray:
        raise SystemExit(f"the tail would read {sorted(stray)} (not a cut, a condition or a weight)")
    tail_arrays = dict(arrays)
    tail_arrays.update({t: np.asarray(v) for t, v in evaluate(src, folded, feeds).items()})
    tail = build(src, "keipilot_tail", renamed(nodes, {v: k_ for k_, v in CUTS.items()}),
                 [helper.make_tensor_value_info(k_, TensorProto.FLOAT, cut[k_]) for k_ in CUTS]
                 + [i for i in g.input if i.name in COND_INPUTS], list(g.output), tail_arrays)
    if any(n.op_type == "Shape" for n in tail.graph.node):
        raise SystemExit("the tail still has Shape nodes")

    mean, std = arrays[MEAN].reshape(-1).astype(float), arrays[STD].reshape(-1).astype(float)
    info = {"n_cams": k, "image_hw": [h, w], "channels": "RGB", "camera_order": "the rig's (wide_narrow: wide, narrow)",
            "head_input": {"name": HEAD_IN, "shape": [1, ch, h, w], "source": STEM_IN},
            "head_outputs": {k_: {"shape": [1, *cut[k_][1:]], "source": v} for k_, v in CUTS.items()},
            "tail_inputs": {**cut, **{i.name: dims(i.type) for i in g.input if i.name in COND_INPUTS}},
            "tail_outputs": outs, "mean": mean.tolist(), "std": std.tolist(),
            "normalization_255": {"mean": (mean * 255).tolist(), "std": (std * 255).tolist()},
            "folded": {"casts_in_head": n_casts, "shape_tensors_in_tail": len(folded)},
            "nodes": {"source": len(g.node), "head": len(head.graph.node), "tail": len(tail.graph.node)}}
    return head, tail, info


# ---------------------------------------------------------------------------------------------------- the check
def obs_feeds(path):
    """The source's inputs on scripts/pi_bench.py --save_input's wide_narrow observation (stand_m saturated)."""
    z = np.load(path)
    return {"imgs": bgr_to_input(list(z["wide_narrow_imgs"])),
            "cond": encode_cond([int(z["wide_narrow_command"])], z["wide_narrow_target_point"][None]),
            "speed": encode_speed([float(z["wide_narrow_speed"])]), "stand": encode_mem([STAND_CAP])}


def random_feeds(n, k, hw, seed=0):
    """n seeded inputs: noise images (RGB 0..255), a random command, target point, speed and stand_m."""
    rng = np.random.default_rng(seed)
    return [{"imgs": rng.integers(0, 256, (1, k, 3, *hw)).astype(np.float32),
             "cond": encode_cond([int(rng.integers(0, 3))], rng.uniform([-5.0, -30.0], [60.0, 30.0])[None]),
             "speed": encode_speed([rng.uniform(0.0, 12.0)]), "stand": encode_mem([rng.uniform(0.0, STAND_CAP)])}
            for _ in range(n)]


def run_split(head_s, tail_s, feeds, mean, std):
    """head image by image (the source's preprocessing in numpy, as the Hailo's normalization does it) then tail."""
    imgs = feeds["imgs"][0]                                                     # (K,3,H,W) RGB 0..255
    x = ((imgs / np.float32(255.0)) - mean) / std
    feats = [head_s.run(None, {HEAD_IN: x[i:i + 1]}) for i in range(len(x))]
    f = {k_: np.concatenate([o[j] for o in feats]) for j, k_ in enumerate(CUTS)}
    names = [o.name for o in tail_s.get_outputs()]
    return dict(zip(names, tail_s.run(names, {**f, **{c: feeds[c] for c in COND_INPUTS}})))


def check(src_bytes, head, tail, all_feeds, mean, std):
    """Largest |head + tail - source| per output over the inputs, and whether tl_probs' argmax always agreed."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = [ort.InferenceSession(b, so, providers=["CPUExecutionProvider"])
            for b in (src_bytes, head.SerializeToString(), tail.SerializeToString())]
    names = [o.name for o in sess[0].get_outputs()]
    diff = {n: 0.0 for n in names}
    tl_agree = True
    for feeds in all_feeds:
        a = dict(zip(names, sess[0].run(names, feeds)))
        b = run_split(sess[1], sess[2], feeds, mean, std)
        for n in names:
            diff[n] = max(diff[n], float(np.abs(a[n] - b[n]).max()))
        tl_agree &= bool(a["tl_probs"].argmax() == b["tl_probs"].argmax())
    return diff, tl_agree


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="a driving-only Mc file of scripts/onnx_drive_only.py")
    ap.add_argument("--out_dir", default="runs/hailo")
    ap.add_argument("--obs", default="runs/raspi/m2/obs.npz", help="scripts/pi_bench.py --save_input's file "
                    "(skipped if absent)")
    ap.add_argument("--n_random", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-5, help="largest difference allowed on any output")
    args = ap.parse_args()

    src = onnx.load(args.src)
    types = tensor_types(src)
    k, hw = dims(types["imgs"])[1], dims(types["imgs"])[3:]
    all_feeds = ([obs_feeds(args.obs)] if args.obs and os.path.exists(args.obs) else []) \
        + random_feeds(args.n_random, k, hw)
    head, tail, info = split(src, all_feeds[0])
    arrays = {t.name: numpy_helper.to_array(t) for t in src.graph.initializer}
    diff, tl_agree = check(src.SerializeToString(), head, tail, all_feeds, arrays[MEAN], arrays[STD])
    print(f"head + tail vs {os.path.basename(args.src)} on {len(all_feeds)} inputs "
          f"({'obs + ' if len(all_feeds) > args.n_random else ''}{args.n_random} seeded): largest difference "
          + ", ".join(f"{n} {d:.2e}" for n, d in diff.items()) + f"; tl argmax always agreed: {tl_agree}")
    if max(diff.values()) > args.tol or not tl_agree:
        raise SystemExit(f"not written: a difference over --tol {args.tol:g}")

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.src))[0]
    files = {p: os.path.join(args.out_dir, f"{stem}_{p}.onnx") for p in ("head", "tail")}
    onnx.save(head, files["head"])
    onnx.save(tail, files["tail"])
    meta = {"source": os.path.basename(args.src), "source_sha256": file_sha256(args.src),
            **{f"{p}_file": os.path.basename(f) for p, f in files.items()},
            **{f"{p}_sha256": file_sha256(f) for p, f in files.items()}, **info,
            "check": {"inputs": len(all_feeds), "obs": os.path.basename(args.obs) if len(all_feeds) > args.n_random
                      else None, "max_abs_diff": diff, "tl_argmax_agree": tl_agree}}
    jpath = os.path.join(args.out_dir, f"{stem}_split.json")
    with open(jpath, "w") as f:
        json.dump(meta, f, indent=1)
    for p, f in files.items():
        print(f"{f}: {meta[p + '_sha256'][:12]}, {info['nodes'][p]} nodes, {os.path.getsize(f) / 1e6:.1f} MB")
    print(f"{jpath}: casts folded in the head {info['folded']['casts_in_head']}, shape tensors folded in the tail "
          f"{info['folded']['shape_tensors_in_tail']}")


if __name__ == "__main__":
    main()
