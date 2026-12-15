"""Round 20: how late the model stops and sets off against the expert (tools/hold_delay_report.py)."""
import json

from tools.hold_delay_report import GROUPS, events, quant, report

KEYS = ["t", "s", "v", "reason", "tl_gt", "tl_pred", "target_model", "target_expert"]
IDX = (0, 2, 3, 6, 7)


def row(t, v, reason, m, e):
    return [t, 0.0, v, reason, 3, 3, m, e]


def test_events_stop_and_start():
    give = GROUPS["give"]
    rows = [row(0.0, 2.8, "stop_sign", 2.8, 2.8),
            row(0.1, 2.8, "yield", 2.8, 0.0),     # the expert holds; the model is 0.3 s late
            row(0.2, 2.6, "yield", 2.8, 0.0),
            row(0.3, 2.0, "yield", 2.8, 0.0),
            row(0.4, 1.2, "yield", 0.3, 0.0),
            row(0.5, 0.2, "yield", 0.0, 0.0),
            row(0.6, 0.0, "cruise", 0.0, 5.5),    # the expert sets off; the model 0.2 s later
            row(0.7, 0.1, "cruise", 0.5, 5.5),
            row(0.8, 0.4, "cruise", 2.5, 5.5)]
    stops, runs, fast_n, starts = events(rows, IDX, give)
    assert stops == [0.3]
    assert runs == 4 and fast_n == 0           # rows 0.1-0.4 move with a held expert; 2.8 is not above 3
    assert starts == [0.2]


def test_events_never_caught_up_and_fast():
    rows = [row(0.0, 6.0, "cruise", 6.0, 6.0),
            row(0.1, 6.0, "crosswalk", 6.0, 0.0),
            row(0.2, 6.0, "crosswalk", 6.5, 0.0)]
    stops, runs, fast_n, starts = events(rows, IDX, GROUPS["cw"])
    assert stops == [None] and runs == 2 and fast_n == 2 and starts == []


def test_report(tmp_path):
    rows = [row(0.0, 2.8, "stop_sign", 2.8, 2.8), row(0.1, 2.8, "yield", 2.8, 0.0)] + \
        [row(0.2 + 0.1 * i, 2.8, "yield", 2.8, 0.0) for i in range(15)] + [row(1.7, 2.0, "yield", 0.0, 0.0)]
    (tmp_path / "osm_sapporo_811.json").write_text(json.dumps({"keys": KEYS, "rows": rows}))
    o = report(str(tmp_path), GROUPS["give"])
    assert o["routes"] == 1 and o["stop"] == [1.6] and o["late_stop"] == ["osm_sapporo_811"]
    assert quant([3.0, 1.0, 2.0], 0.5) == 2.0
