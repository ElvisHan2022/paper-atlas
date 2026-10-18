"""Exports of a saved search: Markdown for a reviewing model, a self-contained shareable page."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export  # noqa: E402

CHECK = {"claims": [{"claim": "Studies validate on one site.", "cites": [1], "verdict": "supported",
                     "reason": "Abstract says single center."}]}
RUN = {
    "run_id": "demo", "query": "postpartum hypertension remote blood pressure monitoring",
    "topic": "Remote blood pressure monitoring after pregnancy", "criteria": "Papers on home BP after delivery.",
    "created_at": "2026-10-18T10:00:00+00:00", "n_candidates": 120, "n_shortlisted": 30,
    "lens": {"label": "Clinical impact"}, "models": {"llm": "claude-haiku-4-5"},
    "sources": {"searched": ["pubmed", "openalex"]},
    "landscape": {"label": "Hypertension", "quadrant": "Crowded, decelerating",
                  "metrics": {"momentum": 23, "crowding": 54, "whitespace": 96},
                  "scores": {"entry_score": 64.6, "fit": 33.3}, "priors": {"data_access": 3},
                  "quality": {"warrant_gap": 0.75, "observations": 2},
                  "also": [{"label": "Maternal and perinatal health"}]},
    "opportunities": {
        "headline": "The handoff is the open ground", "bottom_line": "Monitoring works [1] but follow-up lapses.",
        "gaps": [{"title": "Primary care handoff", "pitch": "Follow-up lapses after delivery.",
                  "why_open": "Programs stop at six weeks [1].", "defense": "One trial extended it [2].",
                  "evidence_strength": "moderate", "angles": [{"angle": "Handoff summary", "how": "Test a one-page summary."}],
                  "mvp": {"title": "Handoff audit", "question": "Who is seen by 12 weeks?", "data": "All of Us",
                          "method": "Cohort study", "validation": "Temporal split", "signal": "Directly useful",
                          "effort_weeks": 6, "difficulty": "low"}, "check": CHECK}],
        "verification": {"supported": 1, "partial": 0, "unsupported": 0, "total": 1}},
    "review": {"overview": "Home BP monitoring is feasible [1].",
               "sections": [{"title": "Results", "summary": "Adherence was high [1, 2].", "key_points": ["Text-based [1]"], "check": CHECK}],
               "verification": {"supported": 1, "partial": 0, "unsupported": 0, "total": 1}},
    "clusters": {"series": [{"name": "Text-message monitoring", "size": 40, "recent_share": 0.3}]},
    "papers": [{"rank": 1, "title": "Text-based <b>BP</b> monitoring", "authors": ["A Hirshberg", "B Downes"], "year": 2018,
                "venue": "BMJ Quality & Safety", "doi": "10.1136/x", "abstract": "We randomized 206 women.",
                "extraction": {"study_design": {"type": "RCT", "data_source": "single center", "sample_size": "206",
                                                "validation": "none"},
                               "results": {"headline": "Higher BP ascertainment"}, "limitations_stated": ["single site"],
                               "evidence": {"study_design": "Methods: 'randomized'"}}},
               {"rank": 2, "title": "Extended follow-up", "authors": [], "year": 2023, "url": "https://example.org/2",
                "abstract": "Follow-up to 12 weeks."}],
    "trials": [{"title": "Remote BP after preeclampsia", "nct_id": "NCT0001", "status": "Recruiting", "has_results": False}],
}


def test_markdown_carries_claims_sources_and_checks_but_nothing_personal():
    md = export.to_markdown(RUN)
    for expected in ("For the model reviewing this export", "## Opportunities to contribute", "### 1. Primary care handoff",
                     "Programs stop at six weeks [1].", "*supported* [1]", "### [1] Text-based <b>BP</b> monitoring",
                     "Abstract: We randomized 206 women.", "Evidence quote (study_design)", "https://doi.org/10.1136/x",
                     "NCT0001", "Momentum** 23", "Also in:** Maternal and perinatal health"):
        assert expected in md, expected
    for personal in ("64.6", "33.3", "entry score", "data_access"):   # entry score and fit are private
        assert personal not in md.lower(), personal


def test_report_is_escaped_linked_and_free_of_personal_scores():
    page = export.to_html(RUN)
    assert page.startswith("<!doctype html>") and "window.print()" in page
    assert "<b>BP</b>" not in page and "&lt;b&gt;BP&lt;/b&gt;" in page   # paper text is escaped
    assert '<a href="#p1">1</a>' in page and 'id="p1"' in page            # citations jump to the papers list
    assert "The handoff is the open ground" in page and "Not externally validated" in page
    assert "64.6" not in page and "33.3" not in page


def test_saved_run_refuses_paths_outside_the_runs_folder(tmp_path, monkeypatch):
    import app
    import config
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    (tmp_path / "ok.json").write_text('{"query": "x"}')
    assert app.saved_run("ok.json") == {"query": "x"}
    for bad in ("../secret.json", "..%2Fsecret.json", "ok.txt", "missing.json"):
        assert app.saved_run(bad) is None
