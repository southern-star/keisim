#!/usr/bin/env python3
"""KeiPilot through ONNX Runtime on one machine (the Raspberry Pi 5, docs/raspi.md M2): how long one control step takes.

Timings: per ONNX file and thread count (ONNX Runtime's intra_op_num_threads), --warmup calls then --runs timed calls
of OnnxAgent.act's work, split into
  pre    stand_update and the session's inputs (the BGR -> RGB float32 images, the condition features)
  infer  the session (path, speed_probs, tl_probs, yield_tta; not seg / depth, as in driving)
  post   decode_speed, the safety layers (as the model's standard set) and the plan follower
and the median and 95th percentile of each:

  uv run scripts/pi_bench.py runs/keipilot.onnx runs/keipilot_mc.onnx --json runs/raspi/m2/bench.json

A fixed observation, so that two machines can be compared: --save_input renders it on the PC (KeiSim's renderer, the
expert drives the first test-suite route for --input_step steps, for each rig the models need), --input times and
dumps the outputs on it, --compare reads another machine's dump:

  uv run scripts/pi_bench.py --save_input runs/raspi/m2/obs.npz                                  # the PC
  uv run scripts/pi_bench.py runs/keipilot.onnx runs/keipilot_mc.onnx --input runs/raspi/m2/obs.npz \
      --dump runs/raspi/m2/out_pi.npz                                                            # the Pi (and the PC)
  uv run scripts/pi_bench.py --compare runs/raspi/m2/out_pc.npz runs/raspi/m2/out_pi.npz

Without --input the images are seeded noise (the timings do not depend on them). A soak run, the temperature and
vcgencmd get_throttled every second with the timings of that second (CSV), the models taking turns if several,
flat out or at the control loop's --rate:

  uv run scripts/pi_bench.py runs/keipilot_mc.onnx --threads 4 --soak 600 --soak_csv runs/raspi/m2/soak_mc.csv
  uv run scripts/pi_bench.py runs/keipilot.onnx --threads 4 --soak 600 --rate 10 --soak_csv runs/raspi/m2/soak_10hz.csv

KeiPilot Mc's head on the Pi's Hailo-8L (docs/raspi.md "Hailo-8L"; keipilot/hailo_agent.py), the rig's images in one
call, transfer included, with the SNR of its maps against the fp32 head on ONNX Runtime (Python 3.13's .venv-hailo):

  .venv-hailo/bin/python scripts/pi_bench.py --hailo runs/hailo/keipilot_mc_drive_head.hef --runs 1000 \\
      --input runs/raspi/m2/obs.npz --head_onnx runs/hailo/keipilot_mc_drive_head.onnx --json runs/hailo/h2_bench.json

and HailoAgent's whole act() (the head on the Hailo, the tail on ONNX Runtime, Mc's safety layers) with --tail:

  .venv-hailo/bin/python scripts/pi_bench.py --hailo runs/hailo/keipilot_mc_drive_head.hef \
      --tail runs/hailo/keipilot_mc_drive_tail.onnx --threads 1 2 4 --runs 500 --input runs/raspi/m2/obs.npz

torch-free: runs on the Pi's `uv sync --extra pi` (--save_input needs only keisim).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keipilot.remote import health  # noqa: E402
from keisim.config import ROUTE_PTS  # noqa: E402

RIG_OF = {1: "front", 2: "wide_narrow"}          # the camera count of a released model -> its rig
# the safety layers as README 5 evaluates each released model (tests/test_onnx_agent.py's MODELS)
SAFETY = {1: dict(brake_hold=True, red_hold=True),
          2: dict(brake_hold=True, red_hold=True, start_hold=True, yield_hold=(4, 1, 3.5, 4, 0.5, 0.5, 10))}
DT = 0.1                                          # one control step (dt 0.05 x action_repeat 2)
OBS_KEYS = ("command", "target_point", "speed", "route_pts", "goal_d")


# ---------------------------------------------------------------------------------------------------- the machine
def machine():
    import onnxruntime as ort
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            models = [ln.split(":", 1)[1].strip() for ln in f if ln.startswith(("model name", "Model"))]
        cpu = models[-1] if models else cpu
    except OSError:
        pass
    return {"host": platform.node(), "system": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
            "cpu": cpu, "cpus": os.cpu_count(), "python": platform.python_version(), "numpy": np.__version__,
            "onnxruntime": ort.__version__}


# ---------------------------------------------------------------------------------------------------- observations
def save_input(path, step, town=None, episode=None):
    """Render one observation per rig of the released models on the same state: the expert drives the first
    test-suite route for `step` control steps with KeiSim's renderer (each rig in its own env, the same seeds)."""
    from keisim.config import EnvConfig, set_camera_rig
    from keisim.env import KeiEnv
    if town is None:
        from scripts.evaluate import SUITES
        town, episode = SUITES["test"][0]
    arrays = {"town": town, "episode": episode, "step": step}
    for rig in RIG_OF.values():
        cfg = set_camera_rig(EnvConfig(), rig)
        cfg.render_seg = False
        env = KeiEnv(cfg)
        obs = env.reset(town_seed=town, episode_seed=episode)
        for _ in range(step):
            obs, _, done, _ = env.step(env.expert_action())
            if done:
                raise SystemExit(f"the route ended before step {step}")
        imgs = np.stack(obs["rgbs"]) if "rgbs" in obs else obs["rgb"][None]
        arrays[f"{rig}_imgs"] = imgs.astype(np.uint8)
        arrays[f"{rig}_speed"] = env.world.ego.v
        for k in OBS_KEYS[:2] + OBS_KEYS[3:]:
            arrays[f"{rig}_{k}"] = np.asarray(obs[k], dtype=np.float32 if k != "command" else np.int64)
        print(f"{rig}: {imgs.shape[0]} image(s) {imgs.shape[1:]}, speed {env.world.ego.v:.2f} m/s, command "
              f"{int(obs['command'])}, target_point {np.round(obs['target_point'], 2).tolist()}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **arrays)
    print(f"saved {path}")


def load_input(path, n_cams):
    """The rig's observation from a --save_input file: (images as act() takes them, command, tp, speed, route, goal)."""
    z = np.load(path)
    rig = RIG_OF[n_cams]
    imgs = z[f"{rig}_imgs"]
    x = imgs[0] if n_cams == 1 else list(imgs)
    return (x, int(z[f"{rig}_command"]), z[f"{rig}_target_point"], float(z[f"{rig}_speed"]),
            z[f"{rig}_route_pts"], float(z[f"{rig}_goal_d"]))


def noise_input(n_cams, hw, seed=0):
    """Seeded noise images and a plain straight-on observation at 5 m/s (for timings)."""
    rng = np.random.default_rng(seed)
    imgs = [rng.integers(0, 256, (*hw, 3), dtype=np.uint8) for _ in range(n_cams)]
    route = np.stack([np.arange(1, ROUTE_PTS + 1) * 5.0, np.zeros(ROUTE_PTS)], -1).astype(np.float32)
    return imgs[0] if n_cams == 1 else imgs, 1, np.array([10.0, 0.0], np.float32), 5.0, route, float("inf")


# ---------------------------------------------------------------------------------------------------- timing
def step_timed(agent, names, obs):
    """One OnnxAgent.act with its three parts timed (seconds). names: unused (kept for the callers)."""
    x, command, tp, speed, route, goal_d = obs
    ms = {}
    action, _ = agent.act(x, command, tp, speed, DT, route=route, goal_d=goal_d, ms=ms)
    return ms["pre"] / 1e3, ms["infer"] / 1e3, ms["post"] / 1e3, action


def stats(ms):
    a = np.asarray(ms)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean()),
            "max": float(a.max())}


def make_agent(path, threads):
    from keipilot.onnx_agent import OnnxAgent, onnx_n_cams
    n = onnx_n_cams(path)
    return OnnxAgent(path, threads=threads, **SAFETY.get(n, {}))


def get_obs(agent, input_path):
    if input_path:
        return load_input(input_path, agent.model.n_cams)
    return noise_input(agent.model.n_cams, agent.model.image_hw)


def bench(path, threads, warmup, runs, input_path):
    agent = make_agent(path, threads)
    names = agent.output_names()
    obs = get_obs(agent, input_path)
    for _ in range(warmup):
        step_timed(agent, names, obs)
    h0 = health()
    parts = np.array([step_timed(agent, names, obs)[:3] for _ in range(runs)]) * 1000.0
    h1 = health()
    res = {"model": os.path.basename(path), "n_cams": agent.model.n_cams, "threads": threads, "runs": runs,
           "pre": stats(parts[:, 0]), "infer": stats(parts[:, 1]), "post": stats(parts[:, 2]),
           "total": stats(parts.sum(1)), "health_before": h0, "health_after": h1}
    return res, agent


def snr_db(ref, x):
    """10 log10(|ref|^2 / |ref - x|^2): how far x is from ref, in dB."""
    ref, x = np.asarray(ref, np.float64), np.asarray(x, np.float64)
    return float(10 * np.log10((ref ** 2).sum() / max(((ref - x) ** 2).sum(), 1e-30)))


def bench_hailo(hef, warmup, runs, input_path, head_onnx=None, n_cams=2):
    """The head on the Hailo (keipilot/hailo_agent.py HailoHead): the rig's images in one call (a batch of n_cams),
    the transfer, the dequantization and the NCHW transpose included. head_onnx: scripts/hailo_split.py's head, to see
    how far the Hailo's maps are from fp32 on ONNX Runtime (SNR per output; docs/raspi.md H3 does it properly)."""
    from keipilot.hailo_agent import HailoHead, normalize
    from keipilot.onnx_agent import file_sha256
    head = HailoHead(hef, n_cams)
    if input_path:
        x = load_input(input_path, n_cams)[0]
    else:
        x = noise_input(n_cams, head.input_shape[:2])[0]
    rgb = [np.ascontiguousarray(b[:, :, ::-1]) for b in (x if isinstance(x, list) else [x])]
    try:
        for _ in range(warmup):
            out = head.run(rgb)
        h0 = health()
        t = []
        for _ in range(runs):
            t0 = time.perf_counter()
            out = head.run(rgb)
            t.append((time.perf_counter() - t0) * 1e3)
        h1 = health()
        res = {**head.info(), "hef": os.path.basename(hef), "sha256": file_sha256(hef), "runs": runs,
               "head": stats(t), "health_before": h0, "health_after": h1}
    finally:
        head.close()
    if head_onnx:
        import onnxruntime as ort
        s = ort.InferenceSession(head_onnx, providers=["CPUExecutionProvider"])
        xs = normalize(rgb)
        ref = [s.run(["proj3", "proj4"], {"x": xs[i:i + 1]}) for i in range(len(xs))]
        res["snr_db_vs_fp32"] = {k: snr_db(np.concatenate([r[j] for r in ref]), out[k])
                                 for j, k in enumerate(("proj3", "proj4"))}
        res["head_onnx"] = os.path.basename(head_onnx)
    return res


def bench_hailo_agent(hef, tail, threads, warmup, runs, input_path):
    """A whole HailoAgent.act (keipilot/hailo_agent.py: the head on the Hailo, the tail on ONNX Runtime, Mc's safety
    layers) on one observation, its parts timed: pre, head, tail, infer (head + tail + the hand-over), post."""
    from keipilot.hailo_agent import HailoAgent
    agent = HailoAgent(hef, tail, threads=threads, **SAFETY[2])
    try:
        x, command, tp, speed = get_obs(agent, input_path)[:4]          # Mc takes no route
        for _ in range(warmup):
            agent.act(x, command, tp, speed, DT, ms={})
        h0 = health()
        parts = []
        for _ in range(runs):
            ms = {}
            agent.act(x, command, tp, speed, DT, ms=ms)
            parts.append(ms)
        h1 = health()
        res = {"model": agent.info()["model"], "hef_sha256": agent.sha256, "tail_sha256": agent.tail_sha256,
               "threads": threads, "runs": runs, "health_before": h0, "health_after": h1,
               **{k: stats([m[k] for m in parts]) for k in ("pre", "head", "tail", "infer", "post")},
               "total": stats([m["pre"] + m["infer"] + m["post"] for m in parts])}
    finally:
        agent.close()
    return res


def dump_outputs(agent, input_path):
    """The raw outputs of a fresh session call on the fixed observation (seg as well)."""
    obs = load_input(input_path, agent.model.n_cams)
    x, command, tp, speed, route, goal_d = obs
    agent.reset()
    feeds = agent.feeds(x, command, tp, speed, agent.stand_m, route if agent.model.route_input else None, goal_d)
    names = agent.output_names(with_seg=True)
    return dict(zip(names, agent.session.run(names, feeds)))


def soak(paths, threads, seconds, csv_path, input_path, rate=0.0):
    """Act for `seconds`, the models taking turns, flat out or (rate) at that many steps a second as the control
    loop would; one CSV row a second: the time, the steps done in it, their median / p95 / max (ms), temperature,
    throttled and the ARM clock."""
    agents = [make_agent(p, threads) for p in paths]
    work = [(a, a.output_names(), get_obs(a, input_path)) for a in agents]
    for a, names, obs in work:
        for _ in range(10):
            step_timed(a, names, obs)
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    rows, t_start = [], time.monotonic()
    t_next, i, sec = t_start + 1.0, 0, []
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "steps", "median_ms", "p95_ms", "max_ms", "temp_c", "throttled", "arm_mhz"])
        while True:
            if rate:            # the next tick of the control loop (a late step starts at once, as in lockstep)
                time.sleep(max(0.0, t_start + i / rate - time.monotonic()))
            a, names, obs = work[i % len(work)]
            i += 1
            sec.append(sum(step_timed(a, names, obs)[:3]) * 1000.0)
            now = time.monotonic()
            if now >= t_next:
                h = health()
                s = stats(sec)
                row = [round(now - t_start, 1), len(sec), round(s["median"], 2), round(s["p95"], 2),
                       round(s["max"], 2), h["temp_c"], h["throttled"], h["arm_mhz"]]
                w.writerow(row)
                f.flush()
                rows.append(row)
                if len(rows) % 60 == 0:
                    print(f"  {row[0]:6.0f} s  {row[1]:3d} steps  median {row[2]:6.1f} ms  p95 {row[3]:6.1f} ms  "
                          f"{row[5]} C  throttled {row[6]}  {row[7]} MHz", flush=True)
                sec, t_next = [], t_next + 1.0
                if now - t_start >= seconds:
                    break
    temps = [r[5] for r in rows if r[5] is not None]
    throttled = sorted({r[6] for r in rows if r[6] is not None})
    print(f"soak {seconds} s: {sum(r[1] for r in rows)} steps, temperature {min(temps, default=None)}..."
          f"{max(temps, default=None)} C, throttled {throttled}, clock {sorted({r[7] for r in rows})} MHz -> {csv_path}")


# ---------------------------------------------------------------------------------------------------- comparison
def compare(a_path, b_path):
    """Two --dump files (the same --input): the largest differences of every output the two share."""
    a, b = np.load(a_path), np.load(b_path)
    print(f"{a_path}  vs  {b_path}")
    worst = {}
    for k in sorted(set(a.files) & set(b.files)):
        if k.startswith("meta_"):
            continue
        x, y = a[k], b[k]
        if x.dtype.kind in "iu":
            d = float((x != y).mean())
            print(f"  {k:32s} {x.shape}  differing cells {d * 100:.3f} %")
        else:
            d = float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max())
            print(f"  {k:32s} {x.shape}  max |diff| {d:.3g}" + (f"  ({d * 1000:.4f} mm)" if k.endswith("/path") else ""))
        out = k.split("/")[-1]
        worst[out] = max(worst.get(out, 0.0), d)
    print("worst per output: " + ", ".join(f"{k} {v:.3g}" for k, v in worst.items()))
    return worst


# ---------------------------------------------------------------------------------------------------- main
def table(results):
    lines = ["| model | threads | pre ms (med / p95) | infer ms (med / p95) | post ms (med / p95) | total ms (med / p95) "
             "| temp C |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        cell = " | ".join(f"{r[k]['median']:.1f} / {r[k]['p95']:.1f}" for k in ("pre", "infer", "post", "total"))
        t = r["health_after"]["temp_c"]
        lines.append(f"| {r['model']} | {r['threads']} | {cell} | {'' if t is None else t} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("onnx", nargs="*", help="ONNX files of scripts/export_onnx.py")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--input", help="a --save_input file: time (and --dump) on that observation, not noise")
    ap.add_argument("--dump", help="with --input: save every model's raw outputs for each thread count (npz)")
    ap.add_argument("--json", help="save the timings and the machine (JSON)")
    ap.add_argument("--soak", type=float, default=0, help="seconds of flat-out running instead of the timings")
    ap.add_argument("--soak_csv", default="runs/raspi/m2/soak.csv")
    ap.add_argument("--rate", type=float, default=0, help="--soak: steps a second (10: the control loop; 0: flat out)")
    ap.add_argument("--save_input", metavar="NPZ", help="render the fixed observation (the PC) and exit")
    ap.add_argument("--input_step", type=int, default=30, help="--save_input: expert steps before the frame")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two --dump files and exit")
    ap.add_argument("--hailo", metavar="HEF", help="time the head on the Hailo-8L instead (scripts/hailo_compile.py's "
                    "HEF; the rig's images in one call) and exit")
    ap.add_argument("--head_onnx", help="with --hailo: scripts/hailo_split.py's head, for the SNR against fp32")
    ap.add_argument("--tail", help="with --hailo: scripts/hailo_split.py's tail: time HailoAgent's whole act() "
                    "(pre, head, tail, post) for each --threads instead of the head alone")
    args = ap.parse_args()

    if args.save_input:
        return save_input(args.save_input, args.input_step)
    if args.compare:
        return compare(*args.compare)
    if args.hailo and args.tail:
        m = machine()
        print(json.dumps(m), "\n", json.dumps(health()), flush=True)
        rs = []
        for t in args.threads:
            r = bench_hailo_agent(args.hailo, args.tail, t, args.warmup, args.runs, args.input)
            rs.append(r)
            print(f"{r['model']} threads {t} ({r['runs']} runs): " + ", ".join(
                f"{k} {r[k]['median']:.2f} / {r[k]['p95']:.2f}" for k in ("pre", "head", "tail", "post", "total"))
                + f" ms (median / p95), {r['health_after']}", flush=True)
        if args.json:
            os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
            with open(args.json, "w") as f:
                json.dump({"machine": m, "warmup": args.warmup, "input": args.input, "hailo_agent": rs}, f, indent=1)
            print(f"saved {args.json}")
        return
    if args.hailo:
        m = machine()
        print(json.dumps(m), "\n", json.dumps(health()), flush=True)
        r = bench_hailo(args.hailo, args.warmup, args.runs, args.input, args.head_onnx)
        print(f"{r['hef']} (images {r['n_cams']}, {r['runs']} runs): head {r['head']['median']:.2f} / "
              f"{r['head']['p95']:.2f} ms (median / p95), max {r['head']['max']:.2f} ms, {r['health_after']}"
              + (f", SNR vs fp32 {r['snr_db_vs_fp32']}" if "snr_db_vs_fp32" in r else ""), flush=True)
        if args.json:
            os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
            with open(args.json, "w") as f:
                json.dump({"machine": m, "warmup": args.warmup, "input": args.input, "hailo": r}, f, indent=1)
            print(f"saved {args.json}")
        return
    if not args.onnx:
        ap.error("give ONNX files (or --save_input / --compare)")
    if args.dump and not args.input:
        ap.error("--dump needs --input")
    m = machine()
    print(json.dumps(m), "\n", json.dumps(health()), flush=True)
    if args.soak:
        return soak(args.onnx, args.threads[0], args.soak, args.soak_csv, args.input, args.rate)

    results, dumps = [], {}
    for path in args.onnx:
        for t in args.threads:
            r, agent = bench(path, t, args.warmup, args.runs, args.input)
            results.append(r)
            print(f"{r['model']} threads {t}: total {r['total']['median']:.1f} / {r['total']['p95']:.1f} ms "
                  f"(infer {r['infer']['median']:.1f}), {r['health_after']}", flush=True)
            if args.dump:
                for k, v in dump_outputs(agent, args.input).items():
                    dumps[f"{r['model']}/t{t}/{k}"] = v
    print("\n" + table(results))
    if args.dump:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump)), exist_ok=True)
        np.savez_compressed(args.dump, **dumps, meta_machine=json.dumps(m))
        print(f"saved {args.dump}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"machine": m, "warmup": args.warmup, "input": args.input, "results": results}, f, indent=1)
        print(f"saved {args.json}")


if __name__ == "__main__":
    main()
