"""Shape rules and the backtest scorer, on made-up yearly counts against a flat baseline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backtest_report  # noqa: E402
import trend_shapes as ts  # noqa: E402

BASE = {y: 10_000 for y in range(2010, 2026)}


def years(*values, start=2010):
    return {start + i: v for i, v in enumerate(values)}


def test_each_rule_on_a_textbook_series():
    cases = {
        "too few": years(*[5] * 16),
        "emerging": years(*[0] * 14, 40, 300),
        "s-curve": years(30, 30, 40, 60, 100, 200, 400, 700, 900, 1000, 1000, 1050, 1050, 1100, 1100, 1100),
        "steady": years(*[100 + 5 * i for i in range(16)]),
        "absorbed": years(*[0] * 5, 50, 200, 800, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000),
        "fad": years(*[0] * 5, 50, 400, 1000, 900, 600, 400, 250, 150, 100, 60, 40),
        "burst-plateau": years(*[0] * 9, 100, 3000, 2000, 1000, 900, 950, 900),
    }
    # absorbed needs a growing baseline: the word holds while the field around it grows
    growing = {y: 10_000 * (1.3 ** max(0, y - 2018)) for y in range(2010, 2026)}
    for shape, counts in cases.items():
        base = growing if shape == "absorbed" else BASE
        assert ts.classify(counts, base, 2025)[0] == shape, shape


def test_replay_only_sees_years_up_to_the_as_of_year():
    counts = years(*[0] * 5, 50, 400, 1000, 900, 600, 400, 250, 150, 100, 60, 40)
    steps = ts.path(counts, BASE, 2025)
    assert steps[0] == (2013, "too few")
    assert ("2015", "emerging") not in steps and (2015, "emerging") in steps
    assert steps[-1][1] == "fad"


def test_history_logs_only_changes(tmp_path):
    hist = tmp_path / "h.csv"
    rows = [{"level": "term", "id": "x", "kind": "all", "shape": "s-curve"}]
    assert len(ts.log_changes(rows, hist)) == 1
    assert ts.log_changes(rows, hist) == []
    rows[0]["shape"] = "absorbed"
    assert ts.log_changes(rows, hist)[0]["previous"] == "s-curve"


def test_backtest_scores_shape_rise_and_lead():
    term = {"id": "x", "group": "Biology", "expect": "fad", "rise": 2016}
    counts = years(*[0] * 5, 50, 400, 1000, 900, 600, 400, 250, 150, 100, 60, 40)
    r = backtest_report.score(term, counts, BASE, 2025)
    assert r["shape_ok"] and r["rise_ok"] and r["flagged"] == 2015 and r["lead"] == 1
