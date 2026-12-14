"""Round 19: the light readings while the car waits at a red near its stop line (tools/tl_stand_report.py)."""
import json

from tools.tl_stand_report import next_stop, report


def _log(path, rows, stops):
    keys = ["t", "s", "v", "reason", "tl_gt", "tl_pred", "target_model", "target_expert"]
    path.write_text(json.dumps({"keys": keys, "rows": rows, "stops": stops, "s_start": 0.0, "result": {}}))


def test_next_stop():
    stops = [[100.0, 3], [300.0, 5]]
    assert next_stop(stops, 95.0, 2.0) == 5.0
    assert next_stop(stops, 101.5, 2.0) == -1.5            # just past the line: still that stop line
    assert next_stop(stops, 103.0, 2.0) == 197.0
    assert next_stop(stops, 400.0, 2.0) is None


def test_report(tmp_path):
    stops = [[100.0, 3]]
    # route A: stands 5 m before the line at red reading red (2 steps), then reads none with a target of 4 m/s
    # (red go), then a moving step and a step far from the line (both left out)
    _log(tmp_path / "3003_9970.json", [
        (0.0, 95.0, 0.0, "red_light", 0, 0, 0.0, 0.0),
        (0.1, 95.0, 0.0, "red_light", 0, 0, 0.0, 0.0),
        (0.2, 95.0, 0.1, "red_light", 0, 3, 4.0, 0.0),
        (0.3, 95.5, 3.0, "red_light", 0, 3, 4.0, 0.0),
        (0.4, 60.0, 0.0, "vehicle", 0, 3, 4.0, 0.0),
    ], stops)
    # route B: yellow read as green while standing (counted, but no red go: the light is yellow), the expert's
    # steps (tl_pred None) and a green light are left out
    _log(tmp_path / "1010_9400.json", [
        (0.0, 98.0, 0.0, "red_light", 1, 2, 3.0, 0.0),
        (0.1, 98.0, 0.0, "red_light", 0, None, None, 0.0),
        (0.2, 98.0, 0.0, "vehicle", 2, 2, 0.0, 0.0),
        (0.3, 99.0, 0.0, "red_light", 0, 4, 2.0, 0.0),      # red with an arrow: a stop reading, not a red go
    ], stops)
    n, c, red, go_n, routes = report(str(tmp_path))
    assert n == 5
    assert (c[0], c[2], c[3], c[4]) == (2, 1, 1, 1)
    assert red == 4 and go_n == 1 and routes == ["3003_9970"]
