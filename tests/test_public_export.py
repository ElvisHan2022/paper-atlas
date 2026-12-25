"""Public export: the whole chain on made-up counts, and nothing personal gets out."""
import csv
import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import baseline_growth  # noqa: E402
import config  # noqa: E402
import keyword_map  # noqa: E402
import landscape  # noqa: E402
import public_export  # noqa: E402
import topic_scan  # noqa: E402
import trend_shapes  # noqa: E402
import yearly_counts  # noqa: E402

TODAY = date(2026, 12, 7)


def fake_counts(tmp_path, monkeypatch):
    """yearly_counts.csv for every job in the real plan, then growth and shapes from it."""
    monkeypatch.setattr(config, "YEARLY_COUNTS_DIR", tmp_path)
    monkeypatch.setattr(config, "KEYWORD_MAP_DIR", tmp_path / "keyword_map")
    fake_keywords(tmp_path / "keyword_map")
    fake_topics(tmp_path)
    rows = []
    for i, (level, id_, label, kind, query) in enumerate(yearly_counts.plan()):
        scale = 1_000_000 if level == "medicine" else 50_000 if level == "ai_medicine" else 50 + i
        counts = {y: int(scale * 1.1 ** (y - 2010)) for y in range(2010, 2027)}
        rows += yearly_counts.rows_for(level, id_, label, kind, query, counts, today=TODAY)
    with open(tmp_path / "yearly_counts.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=yearly_counts.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    baseline_growth.main()
    trend_shapes.main()


def fake_keywords(path):
    """One link between two keywords, as keyword_map.py would leave it."""
    path.mkdir()
    term = {"group": 1, "group_label": "Eyes", "papers": 60, "papers_start": 25, "by_year": "25 60"}
    keyword_map.write_csv(path / "keyword_terms.csv", [{"id": i, "label": i, **term} for i in "ab"],
                          keyword_map.TERM_FIELDS)
    keyword_map.write_csv(path / "keyword_links.csv", [{"a": "a", "b": "b", "shared": 30, "lift": 2}],
                          keyword_map.LINK_FIELDS)
    keyword_map.write_csv(path / "keyword_papers.csv", [{"a": "a", "b": "b", "paper": "W1", "title": "t",
                          "year": 2025}], keyword_map.PAPER_FIELDS)
    (path / "summary.json").write_text(json.dumps({"snapshot": "2026-10-14", "papers": 60, "growth": 2.4,
                                                   "by_year": {"2021": 25, "2025": 60}}), encoding="utf-8")


def fake_topics(path):
    """topics.csv, topic_picks.json and topic_log.csv as a topic scan would leave them."""
    start = {f"T{i}": (f"topic {i}", 1000) for i in range(10)}
    end = {f"T{i}": (f"topic {i}", 1000 + 100 * i) for i in range(10)}
    rows = topic_scan.rank_topics(start, end, start, end, {"medicine": (1, 1),
                                  "ai_medicine": (1, 1)}, picks=2)
    with open(path / "topics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=topic_scan.TOPIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    picks = topic_scan.picks_of(rows)
    (path / "topic_picks.json").write_text(json.dumps({"picks": picks}), encoding="utf-8")
    topic_scan.log_pick_changes({}, picks, path / "topic_log.csv", (2021, 2025), TODAY)


def seed_doc():
    doc = landscape.load_fields(config.LANDSCAPE_SEED_DIR / "fields.json")
    # what an owner's live copy holds: a real fit, so we can check it never leaks
    doc["fields"][0]["scores"]["fit"] = 99.99
    doc["fields"][0]["scores"]["entry_score"] = 88.88
    return doc


def test_export_writes_every_file_with_only_allowlisted_columns(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    fake_counts(tmp_path / "src", monkeypatch)
    export = public_export.build(tmp_path / "src", seed_doc(), TODAY)
    out = tmp_path / "out"
    public_export.write(out, export)
    for name in public_export.SCHEMA:
        assert (out / name).exists(), name
        if name.endswith(".csv"):
            with open(out / name, encoding="utf-8") as f:
                assert next(csv.reader(f)) == public_export.columns(name)
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert all(f"## {name}" in readme for name in public_export.SCHEMA)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["exported"] == "2026-12-07" and meta["last_full_year"] == 2025


def test_nothing_personal_in_the_export(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    fake_counts(tmp_path / "src", monkeypatch)
    out = tmp_path / "out"
    public_export.write(out, public_export.build(tmp_path / "src", seed_doc(), TODAY))
    text = "".join(p.read_text(encoding="utf-8") for p in out.iterdir() if p.name != "README.md")
    for leak in ("99.99", "88.88", "entry_score", "feasibility", "data_access", "mvp_example",
                 "skill_axis", '"signal"', "fit_value"):
        assert leak not in text, leak
    priors = seed_doc()["fields"][0]["mvp_example"]
    assert priors not in text


def test_opportunity_is_recomputed_from_public_metrics_only():
    w = {"momentum": 0.45, "whitespace": 0.35, "inverse_crowding": 0.2}
    m = {"momentum": 60, "whitespace": 40, "crowding": 30}
    assert public_export.opportunity(m, w) == pytest.approx(27 + 14 + 14)
    assert public_export.opportunity({"momentum": 60}, w) is None


def test_a_private_looking_column_stops_the_export():
    with pytest.raises(ValueError, match="fit_value"):
        public_export.check_private({"fields.csv": [{"id": "x", "fit_value": 3}]}, {})
    with pytest.raises(ValueError, match="entry_score"):
        public_export.check_private({}, {"meta": {"entry_score": 1}})


def test_missing_counts_say_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="yearly_counts.py"):
        public_export.build(tmp_path, seed_doc(), TODAY)
