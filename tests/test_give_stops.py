"""keipilot.data.give_stops: the frames near a give-way stop (round 22's --give_stop_share)."""
import numpy as np

from keipilot.data import STEP_S, give_stops


def _data(rows):
    """rows: (episode, step, reason, speed label, v)"""
    a = np.array(rows, np.float64)
    n = len(a)
    return {"src": np.zeros(n, np.int64), "town": np.zeros(n, np.int64), "episode": a[:, 0].astype(np.int64),
            "step": a[:, 1].astype(np.int64), "reason": a[:, 2].astype(np.int64),
            "speed": a[:, 3].astype(np.float32), "v": a[:, 4].astype(np.float32)}


def test_key_frames():
    d = _data([(0, 0, 6, 0.0, 3.0),     # yield, stop, moving: key
               (0, 2, 6, 0.0, 0.5),     # standing already
               (0, 4, 6, 2.0, 3.0),     # the expert still drives
               (0, 6, 0, 0.0, 3.0),     # cruise
               (0, 8, 7, 0.3, 2.0),     # crossing, stop, moving: key
               (0, 10, 4, 0.0, 3.0)])   # red light: not a give-way reason
    key, near = give_stops(d, ["a/x.npz"], window_s=0)
    assert key.tolist() == [True, False, False, False, True, False]
    assert (near == key).all()


def test_window_stays_in_its_episode():
    win = int(round(1.0 / STEP_S))
    rows = [(0, s, 0, 8.0, 8.0) for s in range(0, 40, 2)] + [(1, s, 0, 8.0, 8.0) for s in range(0, 40, 2)]
    rows[10] = (0, 20, 6, 0.0, 4.0)     # episode 0, step 20
    key, near = give_stops(_data(rows), ["a/x.npz"], window_s=1.0)
    assert key.sum() == 1
    steps = np.array([r[1] for r in rows])
    eps = np.array([r[0] for r in rows])
    assert (near == ((eps == 0) & (abs(steps - 20) <= win))).all()


def test_off_by_default_in_train():
    src = open(__file__.replace("tests/test_give_stops.py", "scripts/train.py")).read()
    assert '"--give_stop_share", type=float, default=0.0' in src
    assert "if args.give_stop_share > 0:" in src


def test_train_counts_and_weights_them(tmp_path):
    """train.py prints the count and raises the share; without the option it prints nothing about them."""
    import json
    import os
    import subprocess
    import sys

    from keipilot.data import ShardWriter, write_meta
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rng = np.random.default_rng(0)
    w = ShardWriter(str(tmp_path / "d"), "expert_w00", frames_per_shard=1000)
    for ep in range(6):
        for step in range(0, 60, 2):
            stop = ep == 0 and step == 30               # one give-way stop while moving
            w.add(rng.integers(0, 256, (160, 320, 3), dtype=np.uint8), np.zeros((160, 320), np.uint8),
                  cmd=np.int8(1), tp=np.array([20.0, 0.0], np.float32),
                  path=np.stack([np.arange(1, 11) * 2.0, np.zeros(10)], 1).astype(np.float32),
                  speed=np.float32(0.0 if stop else 5.0), tl=np.int8(3), v=np.float32(4.0),
                  reason=np.int8(6 if stop else 0), town=np.int32(1), episode=np.int64(70 + ep), step=np.int32(step),
                  weather=np.int8(0), virtual=np.bool_(False))
    w.flush()
    write_meta(str(tmp_path / "d"), label_version=8, renderer="keisim")

    def run(out, *extra):
        cmd = [sys.executable, os.path.join(root, "scripts", "train.py"), "--data", str(tmp_path / "d"), "--out",
               str(tmp_path / out), "--epochs", "1", "--bs", "4", "--workers", "1", "--max_iters", "2", "--device",
               "cpu", "--speed_input", "--val_frac", "0.2", "--split_seed", "3", *extra]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=root)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        return r.stdout

    assert "give-way stops" not in run("off")
    log = run("on", "--give_stop_share", "0.3", "--give_stop_window", "1.0")
    assert "give-way stops: " in log
    line = [x for x in log.splitlines() if x.startswith("give-way stops: weight")]
    assert "1 training frames" in log                   # --split_seed 3 puts the stop's episode in training
    assert line and line[0].endswith("share 30.00%")
