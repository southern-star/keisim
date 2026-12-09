"""A driving-only copy of a KeiPilot ONNX file: the outputs driving does not use (seg, depth) taken away with every node
and weight only they needed (docs/raspi.md: on the Pi the seg head and its FPN cost Mc 23 of 159 ms, run even when
the seg is not asked for). The other outputs are the same computation on the same weights, so they come out equal.

  uv run --with onnx scripts/onnx_drive_only.py runs/keipilot_mc.onnx runs/keipilot_mc_drive.onnx
"""
import argparse
import os

import onnx


def prune(model, drop):
    """Remove the outputs `drop` and what only they needed (in place); returns the numbers of nodes before and after."""
    g = model.graph
    keep_out = [o for o in g.output if o.name not in drop]
    if len(keep_out) == len(g.output):
        raise SystemExit(f"none of {sorted(drop)} is an output ({[o.name for o in g.output]})")
    del g.output[:]
    g.output.extend(keep_out)
    need = {o.name for o in keep_out}
    keep = []
    for n in reversed(g.node):                  # nodes are in topological order: walk back from the outputs
        if any(o in need for o in n.output):
            keep.append(n)
            need.update(i for i in n.input if i)
            for a in n.attribute:               # subgraphs (If / Loop): what they read from outside
                for sg in ([a.g] if a.type == onnx.AttributeProto.GRAPH else list(a.graphs)):
                    need.update(i for sn in sg.node for i in sn.input if i)
    before = len(g.node)
    del g.node[:]
    g.node.extend(reversed(keep))
    inits = [t for t in g.initializer if t.name in need]
    del g.initializer[:]
    g.initializer.extend(inits)
    vi = [v for v in g.value_info if v.name in need]
    del g.value_info[:]
    g.value_info.extend(vi)
    return before, len(g.node)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--drop", nargs="+", default=["seg", "depth"], help="outputs to take away (default: seg depth)")
    args = ap.parse_args()
    m = onnx.load(args.src)
    drop = {d for d in args.drop if d in {o.name for o in m.graph.output}}
    before, after = prune(m, drop)
    onnx.checker.check_model(m)
    onnx.save(m, args.dst)
    print(f"{args.dst}: without {sorted(drop)}, {before} -> {after} nodes, "
          f"{os.path.getsize(args.src) / 1e6:.1f} -> {os.path.getsize(args.dst) / 1e6:.1f} MB, "
          f"outputs {[o.name for o in m.graph.output]}")


if __name__ == "__main__":
    main()
