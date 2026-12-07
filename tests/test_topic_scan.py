"""Topic scan: parsing the documented group-by and topics formats, ranking, picks and the log."""
import csv
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import topic_scan  # noqa: E402
import yearly_counts  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
TOTALS = {"medicine": (1_000_000, 1_200_000), "ai_medicine": (50_000, 150_000)}


def test_group_by_page_gives_short_ids_total_and_cursor():
    data = json.loads((FIXTURES / "openalex_group_by_topic.json").read_text())
    groups, total, cursor = topic_scan.parse_topics_page(data)
    assert groups["T10017"] == ("Machine Learning in Healthcare", 41250)
    assert total == 1234567 and cursor


def test_topic_meta_reads_subfield_and_field():
    data = json.loads((FIXTURES / "openalex_topics.json").read_text())
    meta, cursor = topic_scan.parse_topic_meta(data)
    assert meta["T10862"] == ("Radiology, Nuclear Medicine and Imaging", "Medicine")
    assert cursor is None


def made_up(n=30):
    """Topic i grows 1 + i/10 times; AI papers grow 1 + i/5 times."""
    start = {f"T{i}": (f"topic {i}", 1000) for i in range(n)}
    end = {f"T{i}": (f"topic {i}", int(1000 * (1 + i / 10))) for i in range(n)}
    ai0 = {f"T{i}": (f"topic {i}", 100) for i in range(n)}
    ai1 = {f"T{i}": (f"topic {i}", int(100 * (1 + i / 5))) for i in range(n)}
    end["T_small"] = ("too small to rank", 50)
    end["T_new"] = ("new topic", 900)
    return start, end, ai0, ai1


def test_rank_measures_against_the_baseline_and_picks_the_top():
    rows = topic_scan.rank_topics(*made_up(), TOTALS, picks=5)
    by_id = {r["id"]: r for r in rows}
    assert "T_small" not in by_id                        # under the minimum papers
    assert by_id["T_new"]["growth"] is None              # no start-year papers: no ratio
    assert by_id["T29"]["excess"] == round(3.9 / 1.2, 3)
    assert by_id["T29"]["ai_excess"] == round(6.8 / 3.0, 3)
    picked = [r["id"] for r in rows if r["picked"]]
    assert set(picked) == {"T25", "T26", "T27", "T28", "T29"}
    assert by_id["T29"]["picked"] == "#1 by growth; #1 by ai growth"
    assert by_id["T29"]["quadrant"] == "Hot and contested"
    assert 0 < by_id["T0"]["momentum"] < by_id["T29"]["momentum"] <= 100


def test_entering_and_leaving_the_picks_is_logged(tmp_path):
    path = tmp_path / "topic_log.csv"
    old = {"T1": {"label": "a", "why": "#1 by growth"}, "T2": {"label": "b", "why": "#2 by growth"}}
    new = {"T2": {"label": "b", "why": "#1 by growth"}, "T3": {"label": "c", "why": "#2 by growth"}}
    changes = topic_scan.log_pick_changes(old, new, path, (2021, 2025), date(2026, 12, 7))
    assert [(c["id"], c["action"]) for c in changes] == [("T3", "added"), ("T1", "removed")]
    assert topic_scan.log_pick_changes(new, new, path, (2021, 2025)) == []
    with open(path, encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 2


def test_picked_topics_are_counted_by_topic_not_by_words(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "YEARLY_COUNTS_DIR", tmp_path)
    (tmp_path / "topic_picks.json").write_text(json.dumps(
        {"picks": {"T10017": {"label": "Machine Learning in Healthcare", "why": "#1 by growth"}}}))
    jobs = [j for j in yearly_counts.plan() if j[0] == "topic"]
    assert [j[3] for j in jobs] == ["all", "ai"]
    f_all = yearly_counts.params(jobs[0][4])["filter"]
    f_ai = yearly_counts.params(jobs[1][4])["filter"]
    assert f_all.startswith("primary_topic.id:T10017,publication_year:")
    assert "title_and_abstract" not in f_all
    assert f_ai.startswith('primary_topic.id:T10017,title_and_abstract.search:("machine learning"')


def test_hand_log_records_every_watchlist_field_and_backtest_term():
    with open(config.TERM_LOG, encoding="utf-8") as f:
        log = list(csv.DictReader(f))
    assert all(r["reason"] and r["date"] and r["source"] for r in log)
    fields = json.loads((config.LANDSCAPE_SEED_DIR / "fields.json").read_text())["fields"]
    active = {f["id"] for f in fields if f.get("status") == "active"}
    assert active <= {r["id"] for r in log if r["list"] == "watchlist"}
    terms = json.loads(config.BACKTEST_TERMS.read_text())["terms"]
    assert {t["id"] for t in terms} <= {r["id"] for r in log if r["list"] == "backtest"}


def test_farming_and_ecology_topics_are_left_out():
    start, end, ai0, ai1 = made_up()
    meta = {"T29": ("Agronomy and Crop Science", "Agricultural and Biological Sciences"),
            "T28": ("Health Informatics", "Medicine")}
    ids = {r["id"] for r in topic_scan.rank_topics(start, end, ai0, ai1, TOTALS, meta, picks=5)}
    assert "T29" not in ids and "T28" in ids
