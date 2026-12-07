"""OpenAlex counts for the landscape, parsed against a fixture in the documented format."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import refresh_counts  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


def test_openalex_group_by_parses_and_queries_translate():
    data = json.loads((FIXTURES / "openalex_group_by.json").read_text())
    by_year = refresh_counts.parse_group_by(data)
    assert by_year[2021] == 26 and by_year[2025] == 140 and len(by_year) == 6
    obs = refresh_counts.observation(by_year, {2021: 2, 2025: 30})
    assert (obs["n2021"], obs["n2025"], obs["ai2021"], obs["ai2025"]) == (26, 140, 2, 30)
    assert refresh_counts.openalex_terms('"diabetes mellitus, type 2"[MeSH Terms]') == \
        '"diabetes mellitus type 2"'


def test_openalex_counts_only_life_and_health_sciences():
    params = refresh_counts.count_params('"digital twin"')
    assert "primary_topic.domain.id:1|4" in params["filter"]


def test_seed_query_wins_over_the_live_copy():
    seed = {"readmission": {"openalex": "readmission OR readmissions"}}
    live = {"id": "readmission", "queries": {"openalex": '"patient readmission"'}}
    assert refresh_counts.query_for(live, "openalex", seed) == "readmission OR readmissions"
    assert refresh_counts.query_for(live, "openalex", {}) == '"patient readmission"'
    assert refresh_counts.query_for(live, "arxiv", seed) is None


def test_every_active_seed_field_has_an_arxiv_query_and_no_mesh_in_openalex():
    seed = refresh_counts.seed_queries()
    fields = refresh_counts.landscape.load_fields(
        refresh_counts.config.LANDSCAPE_SEED_DIR / "fields.json")["fields"]
    for f in fields:
        if f["status"] != "active":
            continue
        assert seed[f["id"]].get("arxiv"), f["id"]
        oa = seed[f["id"]].get("openalex") or refresh_counts.openalex_terms(f["queries"]["pubmed"])
        assert "MeSH" not in f["queries"]["pubmed"] or seed[f["id"]].get("openalex"), f["id"]
        assert "," not in oa, f["id"]


def test_arxiv_total_parses_and_growth_is_share_adjusted():
    xml = (FIXTURES / "arxiv.xml").read_text()
    assert refresh_counts.parse_total(xml) == 2
    obs = refresh_counts.arxiv_observation(28, 117, 181599, 284162)
    assert (obs["arxiv_2021"], obs["arxiv_2025"]) == (28, 117)
    assert obs["share_adj_2025_vs_2021"] == 2.67
    # absent in 2021: floored at 1 rather than dividing by zero
    assert refresh_counts.arxiv_observation(0, 50, 100, 100)["share_adj_2025_vs_2021"] == 50.0


def test_a_handful_of_arxiv_papers_does_not_count_as_growth():
    def ob(field, source, n2025, adj):
        return {"field": field, "source": source,
                "data": {"arxiv_2025": n2025, "share_adj_2025_vs_2021": adj}}
    obs = [ob("a", "datacite_arxiv", 46, 14.7), ob("b", "datacite_arxiv", 40, 2.0),
           ob("b", "arxiv_api", 4, 2.6)]
    _, _, arxiv = refresh_counts.landscape.latest_counts(obs)
    assert arxiv == {"a": 14.7}   # b's newer count is too small, so it drops out
