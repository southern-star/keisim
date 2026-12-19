"""scripts/pi_dash.py (docs/raspi.md), the Pi's display: which screen the messages make, and the page and its events over
loopback, from the demo and from a real Publisher."""
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

zmq = pytest.importorskip("zmq")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from keipilot import telemetry as tm  # noqa: E402

spec = importlib.util.spec_from_file_location("pi_dash", os.path.join(ROOT, "scripts", "pi_dash.py"))
pd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pd)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _events(url, want, timeout=15):
    """The first events of /events, until every kind in want has come: {kind: data}."""
    got, kind, t_end = {}, None, time.time() + timeout
    with urllib.request.urlopen(url + "/events", timeout=timeout) as r:
        assert r.headers["Content-Type"] == "text/event-stream"
        while set(want) - set(got):
            assert time.time() < t_end, f"only {list(got)}"
            line = r.readline().decode().rstrip("\n")
            if line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: "):
                got.setdefault(kind, json.loads(line[6:]))
    return got


def _wait_for(url, timeout=20):
    t_end = time.time() + timeout
    while True:
        try:
            return urllib.request.urlopen(url + "/", timeout=2)
        except (urllib.error.URLError, OSError):
            if time.time() > t_end:
                raise
            time.sleep(0.1)


def test_the_demo_serves_the_page_and_its_events():
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([sys.executable, "scripts/pi_dash.py", "--demo", "run", "--bind", f"127.0.0.1:{port}"],
                            cwd=ROOT, stdout=subprocess.DEVNULL)
    try:
        with _wait_for(url) as r:
            page = r.read().decode("utf-8")
            assert r.status == 200 and "アクセル" in page
        e = _events(url, ("status", "step"))
        assert e["status"]["screen"] == "run" and e["status"]["health"]["hailo_c"] > 0
        assert {"steer", "throttle", "brake", "wheel_deg", "tyre_deg"} <= set(e["step"])
        with pytest.raises(urllib.error.HTTPError) as no:
            urllib.request.urlopen(url + "/../scripts/pi_dash.py", timeout=5)
        assert no.value.code == 404
    finally:
        proc.kill()
        proc.wait(10)


def test_the_buttons():
    """Close and power off: only with --buttons, only for this machine's own page; why it failed comes back."""
    done, why = [], {}
    hub = pd.Hub()
    plain = pd.make_server(hub, "127.0.0.1:0")
    httpd = pd.make_server(hub, "127.0.0.1:0", act=lambda name: done.append(name) or why.get(name))
    for s in (plain, httpd):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    url, no_buttons = (f"http://127.0.0.1:{s.server_address[1]}" for s in (httpd, plain))

    def post(url, **headers):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, b"", headers, method="POST"), timeout=5) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as ex:
            return ex.code, ex.read()

    own = {"X-KeiDash": "1"}
    try:
        assert _events(url, ("status",))["status"]["buttons"] is True
        assert _events(no_buttons, ("status",))["status"]["buttons"] is False
        assert post(no_buttons + "/poweroff", **own)[0] == 404
        assert post(url + "/reboot", **own)[0] == 404
        assert post(url + "/poweroff")[0] == 403                                # a form on another site's page
        assert post(url + "/poweroff", Host="evil.example:8090", **own)[0] == 403       # its name pointed at 127.0.0.1
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url + "/poweroff", timeout=5)                # a GET does nothing
        assert done == []
        assert post(url + "/close", **own) == (200, {"error": None})
        why["poweroff"] = "Interactive authentication required."
        code, body = post(url + "/poweroff", **own)
        assert code == 500 and json.loads(body) == {"error": why["poweroff"]}
        assert done == ["close", "poweroff"]
    finally:
        for s in (plain, httpd):
            s.shutdown()
            s.server_close()


def test_a_button_that_cannot_says_why(monkeypatch):
    monkeypatch.setitem(pd.ACTIONS, "close", (sys.executable, "-c", "import sys; sys.exit('no such unit')"))
    assert pd.act("close") == "no such unit"
    monkeypatch.setitem(pd.ACTIONS, "close", (sys.executable, "-c", ""))
    assert pd.act("close") is None
    monkeypatch.setitem(pd.ACTIONS, "close", ("no-such-program-here",))
    assert pd.act("close")


def test_the_page_loads_nothing_from_elsewhere():
    page = open(pd.PAGE, encoding="utf-8").read()
    assert not re.search(r"""(src|href)\s*=\s*["'](?!data:)|@import|url\(|https?://""", page)


def test_the_screens():
    """Driving, waiting (after a bye, before the first act, when the PC goes without a bye) and the server gone."""
    now = [100.0]
    hub = pd.Hub(clock=lambda: now[0])
    steps = list(pd.demo_steps())
    assert hub.screen() == ("down", "server")               # nothing heard yet
    hub.put(pd.demo_status("idle", 0))
    assert hub.screen() == ("wait", "idle") and hub.view()["last"] is None
    hub.put(pd.demo_status("episode", 0))
    assert hub.screen() == ("wait", "ready")                # reset, no act yet
    for m in steps[:30]:
        now[0] += 0.1
        hub.put(m)
        assert hub.screen() == ("run", None)
    assert hub.view()["last"] is None
    hub.put(pd.demo_status("idle", 0))                      # bye
    v = hub.view()
    assert (v["screen"], v["why"]) == ("wait", "idle")
    assert v["last"]["episode"] == "demo" and v["last"]["steps"] == 30 and 14 < v["last"]["act_ms"] < 18
    hub.put({**steps[0], "episode": "1000:9001"})           # the next episode: at once, before its first status
    assert hub.screen() == ("run", None) and hub.view()["episode"] == "1000:9001"
    for _ in range(6):                                      # the PC is cut off: the statuses go on, the acts do not
        now[0] += 1.0
        hub.put({**pd.demo_status("episode", 0), "episode": "1000:9001"})
    assert hub.screen() == ("wait", "quiet") and hub.view()["last"]["steps"] == 1
    now[0] += pd.DOWN_S + 0.1                               # and now the server
    v = hub.view()
    assert (v["screen"], v["why"]) == ("down", "server") and "model" not in v
    hub.put({"type": "another version's"})
    hub.put(["not a message"])
    assert hub.screen()[0] == "down"


def test_the_angles_of_the_step_event():
    hub = pd.Hub(ratio=15)
    hub.put({**next(pd.demo_steps()), "steer": 1.0})
    assert hub.step["wheel_deg"] == pytest.approx(-515.7) and hub.step["tyre_deg"] == pytest.approx(34.4)
    hub = pd.Hub()
    hub.put({**next(pd.demo_steps()), "steer": -1.0})
    assert hub.step["wheel_deg"] == 450.0                   # to the right: clockwise


def test_the_rate_and_the_times():
    """The last RATE_S seconds' rate and medians; a one-session server has infer, the Hailo one head and tail as well."""
    now = [0.0]
    hub = pd.Hub(clock=lambda: now[0])
    for i, m in enumerate(list(pd.demo_steps())[:60]):
        now[0] = 0.1 * i
        hub.put({**m, "ms": {"pre": 1.0, "infer": 40.0 if i < 30 else 20.0, "post": 0.5, "total": 22.0}})
        assert (hub.view()["rate"] is None) == (i == 0)
    r = hub.view()["rate"]
    assert r["hz"] == pytest.approx(10.0) and r["ms"] == {"pre": 1.0, "infer": 20.0, "post": 0.5, "total": 22.0}
    assert len(hub.recent) <= 22
    hub.put({**m, "seq": 0})                                # the same route again: its own count, its own rate
    assert len(hub.act_ms) == 1 and hub.rate() is None


def test_record_and_replay(tmp_path):
    """What a recorder kept comes back as it was, spaced as it was; a cut-off last line and a long gap do no harm."""
    path, steps = str(tmp_path / "drive.jsonl"), list(pd.demo_steps())[:20]
    record = pd.Recorder(path)
    sent = [{**pd.demo_status("episode", 0), "t": 1000.0}] + [{**m, "t": 1000.0 + 0.1 * (i + 1)} for i, m in enumerate(steps)]
    sent[11:] = [{**m, "t": m["t"] + 3600} for m in sent[11:]]      # the Pi's clock was set meanwhile
    for m in sent:
        record(tm.encode(m))
    record(b'{"v":1,"type":"step","t":10')                  # the power went here
    record.close()
    record(b"{}")                                           # closed: nothing happens
    with pytest.raises(FileExistsError):
        pd.Recorder(path)

    now, got = [50.0], []
    hub = SimpleNamespace(put=lambda m: got.append((now[0], m)))
    pd.replay(hub, path, sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0], times=2)
    assert [m for _, m in got] == sent * 2
    t = [t - got[0][0] for t, _ in got[:len(sent)]]
    assert t[10] == pytest.approx(1.0) and t[11] - t[10] == pytest.approx(pd.MAX_GAP_S)
    assert t[-1] - t[11] == pytest.approx(0.9)


def test_a_recording_that_fails_does_not_stop_the_display():
    class Full:
        def write(self, data):
            raise OSError(28, "No space left on device")

        def close(self):
            raise OSError(28, "No space left on device")

    record = pd.Recorder.__new__(pd.Recorder)
    record.f = Full()
    record(b"{}")
    record(b"{}")
    assert record.f is None


def test_from_the_servers_publisher_and_again_after_it_restarts():
    """receive() on a real PUB socket: the messages arrive, the server's end is seen, a new server is found again."""
    addr, hub, stop, kept = f"tcp://127.0.0.1:{_free_port()}", pd.Hub(), [], []
    thread = threading.Thread(target=pd.receive, args=(hub, addr, lambda: bool(stop), kept.append), daemon=True)
    thread.start()
    httpd = pd.make_server(hub, "127.0.0.1:0")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    agent = SimpleNamespace(info=lambda: {"model": "m.onnx", "n_cams": 2}, safety={"brake_hold": True})
    server = SimpleNamespace(agent=agent, episode="1000:9000", latest_health={"temp_c": 45.0}, last_act=None)
    act = {"head": {"seq": 0, "t_sim": 0.0, "dt": 0.1, "speed": 3.0, "command": 1, "target_point": [9.0, 0.0]},
           "action": [0.5, 0.25, 0.0], "stand_m": 1.0, "ms": {"total": 16.0},
           "p": {"path": [[2.0, 0.0]], "target_speed": 4.0, "tl": 2, "tl_probs": [0, 0, 1, 0]}}
    try:
        assert _events(url, ("status",))["status"]["screen"] == "down"
        for seq0 in (0, 100):                               # the second: a server started again
            pub = tm.Publisher(addr, ctx=zmq.Context()).attach(server)
            before, t_end = hub.n_step, time.time() + 20
            while hub.n_step < before + 3:
                assert time.time() < t_end, "nothing arrived"
                act["head"]["seq"] += 1
                server.last_act = act
                pub.step(server)
                time.sleep(0.05)
            e = _events(url, ("status", "step"))
            assert e["status"]["screen"] == "run" and e["status"]["model"] in ("m", None)
            assert e["step"]["wheel_deg"] == -225.0 and e["step"]["throttle"] == 0.25
            pub.close()
        assert thread.is_alive()
        assert sum(json.loads(x)["type"] == "step" for x in kept) == hub.n_step         # record gets every message
    finally:
        stop.append(1)
        thread.join(5)
        httpd.shutdown()
        httpd.server_close()
