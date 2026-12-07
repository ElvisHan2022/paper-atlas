"""Excess growth against baselines, on made-up counts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import baseline_growth as bg  # noqa: E402


def test_baselines_follow_the_nesting():
    assert bg.baseline_of("medicine", "all") is None
    assert bg.baseline_of("ai_medicine", "all")[0] == "medicine"
    assert bg.baseline_of("field", "all")[0] == "medicine"
    assert bg.baseline_of("field", "ai")[0] == "ai_medicine"
    assert bg.baseline_of("term", "all", "AI methods")[0] == "ai_medicine"
    assert bg.baseline_of("term", "all", "Biology")[0] == "medicine"


def test_keeping_pace_is_one_and_doubling_the_tide_is_two():
    base = {2021: 1000, 2025: 2000}
    assert bg.compare({2021: 50, 2025: 100}, base, 2021, 2025)["excess"] == 1.0
    assert bg.compare({2021: 50, 2025: 200}, base, 2021, 2025)["excess"] == 2.0


def test_tiny_start_counts_are_new_not_a_ratio():
    base = {2021: 1000, 2025: 2000}
    new = bg.compare({2021: 1, 2025: 900}, base, 2021, 2025, min_count=20)
    assert new["excess"] is None and new["note"] == "new"
    assert bg.compare({2021: 1, 2025: 3}, base, 2021, 2025, min_count=20)["note"] == "too few"


def test_rows_skip_medicine_and_cover_every_window():
    series = {("medicine", "medicine", "all"): {2017: 10, 2021: 10, 2025: 20},
              ("field", "x", "all"): {2017: 30, 2021: 30, 2025: 90}}
    labels = {k: k[1] for k in series}
    rows = bg.growth_rows(series, labels, {}, windows=((2017, 2021), (2021, 2025)))
    assert [(r["id"], r["end"], r["excess"]) for r in rows] == [("x", 2021, 1.0), ("x", 2025, 1.5)]
