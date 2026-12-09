#!/usr/bin/env python3
"""The Raspberry Pi's side of the LAN link (docs/raspi.md, keipilot/remote.py): KeiPilot's whole act() on an ONNX
file, for one PC at a time (ZeroMQ REP, protocol v1).

  uv run scripts/pi_server.py --onnx runs/keipilot.onnx --bind tcp://0.0.0.0:5555 --threads 4

The safety layers are what the PC's configure sets (none until then). Every episode's step times are printed when it
ends. torch-free (uv sync --extra pi). Ctrl-C stops it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keipilot.onnx_agent import OnnxAgent  # noqa: E402
from keipilot.remote import PORT, AgentServer, code_sha256, health, serve  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--onnx", required=True, help="a file of scripts/export_onnx.py")
    ap.add_argument("--bind", default=f"tcp://0.0.0.0:{PORT}")
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime's intra-op threads (docs/raspi.md M2)")
    ap.add_argument("--quiet", action="store_true", help="no line per refused request / episode")
    args = ap.parse_args()

    def log(msg):
        if not args.quiet:
            print(time.strftime("%H:%M:%S"), msg, flush=True)

    agent = OnnxAgent(args.onnx, threads=args.threads)
    info = agent.info()
    print(json.dumps({k: info[k] for k in ("model", "sha256", "n_cams", "onnxruntime", "providers", "threads")}),
          flush=True)
    print(f"code {code_sha256()}, {health()}, listening on {args.bind}", flush=True)
    try:
        serve(AgentServer(agent, log=log), args.bind)
    except KeyboardInterrupt:
        print("stopped", flush=True)


if __name__ == "__main__":
    main()
