#!/usr/bin/env python3
"""The Raspberry Pi's side of the LAN link (docs/raspi.md, keipilot/remote.py): KeiPilot's whole act() on an ONNX
file, for one PC at a time (ZeroMQ REP, protocol v1).

  uv run scripts/pi_server.py --onnx runs/keipilot.onnx --bind tcp://0.0.0.0:5555 --threads 4

KeiPilot Mc with its head on the Hailo-8L (keipilot/hailo_agent.py HailoAgent; docs/raspi.md "Hailo-8L", H4), in the
Python 3.13 environment that has HailoRT's hailo_platform:

  .venv-hailo/bin/python scripts/pi_server.py --hailo runs/hailo/keipilot_mc_drive_head.hef \
      --tail runs/hailo/keipilot_mc_drive_tail.onnx --threads 4

hello then says backend "hailo" and gives the HEF's, the tail's and the source ONNX's sha256 (a PC's --shadow runs
the source); act's ms has head and tail.

--telemetry publishes what the server is doing (the controls, the safety layers, the temperatures) for a display on the
Pi, after each reply (keipilot/telemetry.py; off by default, and the PC's replies are the same either way).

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
from keipilot.telemetry import ADDR as TELEMETRY, Publisher  # noqa: E402

SHOWN = ("model", "sha256", "n_cams", "onnxruntime", "providers", "threads", "backend", "hailort", "tail_sha256",
         "source_sha256")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    model = ap.add_mutually_exclusive_group(required=True)
    model.add_argument("--onnx", help="a file of scripts/export_onnx.py")
    model.add_argument("--hailo", metavar="HEF", help="KeiPilot Mc's head on the Hailo-8L (scripts/hailo_compile.py's "
                       "HEF; with --tail)")
    ap.add_argument("--tail", help="--hailo: scripts/hailo_split.py's tail ONNX (its split json beside it)")
    ap.add_argument("--bind", default=f"tcp://0.0.0.0:{PORT}")
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime's intra-op threads (docs/raspi.md M2)")
    ap.add_argument("--telemetry", nargs="?", const=TELEMETRY, metavar="ADDR",
                    help=f"publish each act and the status there, for a display on the Pi (no ADDR: {TELEMETRY})")
    ap.add_argument("--quiet", action="store_true", help="no line per refused request / episode")
    args = ap.parse_args()
    if args.hailo and not args.tail:
        ap.error("--hailo needs --tail")

    def log(msg):
        if not args.quiet:
            print(time.strftime("%H:%M:%S"), msg, flush=True)

    if args.hailo:
        from keipilot.hailo_agent import HailoAgent
        agent = HailoAgent(args.hailo, args.tail, threads=args.threads)
    else:
        agent = OnnxAgent(args.onnx, threads=args.threads)
    info = agent.info()
    print(json.dumps({k: info[k] for k in SHOWN if k in info}), flush=True)
    print(f"code {code_sha256()}, {health()}, listening on {args.bind}", flush=True)
    server, pub = AgentServer(agent, log=log), None
    if args.telemetry:
        try:
            pub = Publisher(args.telemetry, log=log).attach(server)
            print(f"telemetry on {args.telemetry}", flush=True)
        except Exception as ex:                 # e.g. the port is taken: the driving does without it
            print(f"no telemetry on {args.telemetry}: {type(ex).__name__}: {ex}", flush=True)
    try:
        serve(server, args.bind, after_reply=pub.step if pub else None)
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        if pub:
            pub.close()
        if hasattr(agent, "close"):
            agent.close()


if __name__ == "__main__":
    main()
