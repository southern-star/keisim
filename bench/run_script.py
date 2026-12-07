#!/usr/bin/env python3
"""Run scripts/evaluate.py or scripts/train.py unchanged, with three optional patches set by environment variables:

  KEI_DEVICE=cpu|mps|cuda   device of every KeiPilotAgent (evaluate.py builds the agent without a device, so it
                            uses CUDA if there is one and the CPU otherwise; this is how its agent runs on MPS)
  KEI_AMP=bf16|fp16         MPS only: train.py / agent.py autocast to bf16 only on CUDA (torch.autocast("cuda")),
                            a no-op on MPS; this turns it into autocast("mps", dtype) and the agent's amp on.
                            Unset: unchanged (fp32 on MPS; CUDA keeps its own bf16).
  KEI_STEP_TIMES=PATH       write the time of every optimizer step (a global post-step hook, after a device
                            synchronize) to PATH as JSON at exit: train.py's time per iteration, data loading
                            included, validation excluded.

The patches sit at module level, so evaluate.py's spawned workers (which re-import this file as __mp_main__)
get them too. evaluate.py is imported as a module, so that its workers find run_route.

Usage: uv run python bench/run_script.py scripts/evaluate.py|scripts/train.py <the script's args>
"""
from __future__ import annotations

import atexit
import json
import os
import runpy
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import keipilot.agent as _agent  # noqa: E402

_DEV = os.environ.get("KEI_DEVICE")
_AMP = os.environ.get("KEI_AMP", "off")

if _DEV:
    _init_dev = _agent.KeiPilotAgent.__init__

    def _with_device(self, ckpt, device=None, *a, **kw):
        _init_dev(self, ckpt, device or _DEV, *a, **kw)

    _agent.KeiPilotAgent.__init__ = _with_device

if _AMP in ("bf16", "fp16") and torch.backends.mps.is_available():
    _DT = torch.bfloat16 if _AMP == "bf16" else torch.float16
    _Autocast = torch.autocast

    class _MPSAutocast(_Autocast):
        def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
            if device_type == "cuda":
                device_type, dtype = "mps", _DT
            super().__init__(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)

    torch.autocast = _MPSAutocast
    _init_amp = _agent.KeiPilotAgent.__init__

    def _with_amp(self, *a, **kw):
        _init_amp(self, *a, **kw)
        if str(self.device).startswith("mps"):
            self.amp = True

    _agent.KeiPilotAgent.__init__ = _with_amp


def _install_step_timer(path):
    times = []

    def hook(opt, args, kwargs):
        p = next((p for g in opt.param_groups for p in g["params"]), None)
        if p is not None and p.device.type == "cuda":
            torch.cuda.synchronize()
        elif p is not None and p.device.type == "mps":
            torch.mps.synchronize()
        times.append(time.perf_counter())

    from torch.optim.optimizer import register_optimizer_step_post_hook
    register_optimizer_step_post_hook(hook)
    atexit.register(lambda: json.dump({"step_times": times}, open(path, "w")))


if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    if os.environ.get("KEI_STEP_TIMES"):
        _install_step_timer(os.environ["KEI_STEP_TIMES"])
    print(f"[run_script] {os.path.basename(script)} device={_DEV or 'default'} amp={_AMP}", flush=True)
    if os.path.basename(script) == "evaluate.py":
        import evaluate
        evaluate.main()
    else:
        runpy.run_path(script, run_name="__main__")
