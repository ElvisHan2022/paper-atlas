"""Yearly counts: query building and rows, against the documented OpenAlex group-by format."""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import refresh_counts  # noqa: E402
import yearly_counts  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


def test_medicine_level_has_no_search_but_keeps_the_domain_filter():
    p = yearly_counts.params()
    assert "title_and_abstract.search" not in p["filter"]
    assert "primary_topic.domain.id:1|4" in p["filter"]
    assert "publication_year:2010-2026" in p["filter"]
    assert "type:article|review" in p["filter"]
    term = yearly_counts.params('"blockchain"')["filter"]
    assert term.startswith('title_and_abstract.search:"blockchain",')


def test_rows_zero_fill_the_window_and_mark_the_partial_year():
    data = json.loads((FIXTURES / "openalex_group_by.json").read_text())
    counts = refresh_counts.parse_group_by(data)
    rows = yearly_counts.rows_for("term", "x", "x", "all", '"x"', counts, years=(2019, 2026),
                                  today=date(2026, 12, 7))
    assert [r["year"] for r in rows] == list(range(2019, 2027))
    assert rows[0]["count"] == 0 and rows[2]["count"] == 26          # 2019 absent, 2021 = 26
    assert [r["partial_year"] for r in rows][-2:] == [False, True]   # 2025 full, 2026 partial


def test_plan_covers_every_level_and_every_frozen_term(monkeypatch):
    monkeypatch.setattr(yearly_counts, "topic_picks", lambda: {})
    jobs = yearly_counts.plan()
    levels = {j[0] for j in jobs}
    assert levels == {"medicine", "ai_medicine", "field", "term", "check"}
    terms = json.loads(config.BACKTEST_TERMS.read_text())["terms"]
    assert sum(1 for j in jobs if j[0] == "term") == len(terms)
    fields = [j for j in jobs if j[0] == "field"]
    assert len(fields) % 2 == 0 and all(" AND (" in j[4] for j in fields if j[3] == "ai")
    assert all("," not in (j[4] or "") for j in jobs)   # a comma would start a new OpenAlex filter


def test_absorption_checks_are_counted_in_pairs_and_logged():
    import csv
    checks = json.loads(config.ABSORPTION_CHECKS.read_text())["checks"]
    pairs = {}
    for c in checks:
        pairs.setdefault(c["pair"], set()).add(c["role"])
    assert all(roles == {"old word", "new word"} for roles in pairs.values())
    jobs = [j for j in yearly_counts.plan() if j[0] == "check"]
    assert len(jobs) == 2 * len(checks)
    new = next(c for c in checks if c["id"] == "cardiac_waveform")
    assert " NOT (" in new["query"] and "," not in new["query"]   # never counts a paper saying ECG
    assert yearly_counts.params(new["query"])["filter"].startswith("title_and_abstract.search:(waveform")
    with open(config.TERM_LOG, encoding="utf-8") as f:
        logged = {r["id"] for r in csv.DictReader(f) if r["list"] == "absorption-check"}
    assert {c["id"] for c in checks} <= logged
