"""Keyword map: links come from shared papers, chance is subtracted, and choices stay logged."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import keyword_map  # noqa: E402
import public_export  # noqa: E402
import snapshot_scan  # noqa: E402


def paper(i, terms, year=2025, topic="T1", cited=0):
    return {"id": f"W{i}", "title": f"Paper {i}", "year": year, "topic": topic, "cited": cited,
            "terms": terms}


@pytest.fixture
def small(monkeypatch):
    for name, value in {"TERMS": 4, "RISERS": 1, "RISER_MIN": 5, "LINK_MIN": 5,
                        "LINKS_PER_TERM": 2, "GROUP_MIN": 1}.items():
        monkeypatch.setattr(config, f"KEYWORD_MAP_{name}", value)


def sky():
    """Eyes and hearts never meet; 'model' is on everything; 'agent' appears only in 2025."""
    papers, n = [], 0
    for year, k in ((2021, 25), (2023, 30), (2025, 60)):
        for i in range(k):
            for pair in (["retina", "glaucoma"], ["ECG", "arrhythmia"]):
                n += 1
                papers.append(paper(n, pair + ["model"], year, cited=i))
    papers += [paper(1000 + i, ["agents", "retina", "model"]) for i in range(20)]
    return papers


WORDS = {"merge": [], "left_out": [{"why": "on everything", "words": ["model"]}],
         "labels": {"ecg": "ECG"}, "groups": [{"name": "Eyes", "anchor": "glaucoma"},
                                              {"name": "Heart", "anchor": "ecg"}]}


def test_links_groups_and_risers(small):
    terms, links, behind, tide = keyword_map.build(sky(), WORDS, {}, {"model"})
    by_id = {t["id"]: t for t in terms}
    assert set(by_id) == {"retina", "glaucoma", "ecg", "arrhythmia", "agents"}
    pairs = {(k["a"], k["b"]) for k in links}
    assert ("arrhythmia", "ecg") in pairs and ("glaucoma", "retina") in pairs
    assert not any({a, b} & {"ecg"} and {a, b} & {"retina", "glaucoma"} for a, b in pairs)
    assert by_id["ecg"]["group_label"] == "Heart" and by_id["retina"]["group_label"] == "Eyes"
    assert by_id["ecg"]["label"] == "ECG"
    assert by_id["agents"]["rising"] == "new" and by_id["agents"]["why"] == "#1 riser"
    assert tide["by_year"][2021] == 50
    assert by_id["ecg"]["by_year"].split()[-1] == "60"
    first = next(r for r in behind if (r["a"], r["b"]) == ("arrhythmia", "ecg"))
    assert first["title"].startswith("Paper ") and first["year"] in (2023, 2025)


def test_lift_is_one_when_unrelated():
    papers = [paper(i, {t for t, on in (("a", i % 2), ("b", i % 4 < 2)) if on}) for i in range(400)]
    stats = keyword_map.link_stats(papers, {"a", "b"}, (2023, 2025))
    assert stats["a", "b"]["lift"] == pytest.approx(1)
    assert stats["a", "b"]["strength"] == pytest.approx(0)


def test_tiny_groups_join_their_closest_neighbour():
    g = keyword_map.nx.Graph()
    g.add_weighted_edges_from([("a", "b", 1), ("b", "c", 1), ("c", "d", 1), ("x", "y", 1),
                               ("x", "a", .5), ("p", "q", 1)])
    found = keyword_map.join_small([set("abcd"), set("xy")], g)
    assert found == [set("abcdxy")]
    assert len(keyword_map.join_small([set("abcd"), set("pq")], g)) == 2


def test_spellings_merge_once():
    papers = [paper(1, ["LLMs", "large language models"]), paper(2, ["digital twin"]),
              paper(3, ["digital twins", "Alzheimer\u2019s disease"]), paper(4, ["digital twins"])]
    keyword_map.clean_terms(papers, {"llms": "large language models"}, set())
    assert papers[0]["terms"] == {"large language models"}
    assert papers[1]["terms"] == {"digital twins"}
    assert "alzheimer's disease" in papers[2]["terms"]


def test_farming_left_out_and_ids_unique(tmp_path):
    path = tmp_path / "papers.jsonl"
    rows = [paper(1, ["x"]), paper(1, ["x"]), paper(2, ["crops"], topic="T2")]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    fields = {"T1": "Medicine", "T2": config.TOPIC_SCAN_EXCLUDE_FIELDS[0]}
    assert [p["id"] for p in keyword_map.read_papers(path, fields)] == ["W1"]


def test_word_list_is_consistent():
    """Every omission has a reason, nothing is merged into two places, names have an anchor."""
    words, merge, left_out = keyword_map.load_words()
    assert all(b["why"] for b in words["left_out"]) and all(m["why"] for m in words["merge"])
    spellings = [keyword_map.fold(s) for m in words["merge"] for s in m["spellings"]]
    assert len(spellings) == len(set(spellings))
    targets = {keyword_map.fold(m["into"]) for m in words["merge"]}
    assert not targets & set(spellings), "a merge target is itself merged elsewhere"
    assert not left_out & (targets | set(spellings))
    assert words["log"] and all(g["name"] and g["anchor"] for g in words["groups"])


def test_scan_rebuilds_abstracts_and_matches_ai_terms():
    index = {"networks": [2], "Neural": [1], "Deep": [0]}
    assert snapshot_scan.rebuild_abstract(index) == "Deep Neural networks"
    assert snapshot_scan.rebuild_abstract(json.dumps(index)) == "Deep Neural networks"
    ai = snapshot_scan.ai_pattern()
    assert ai.search("Deep Neural networks") and ai.search("Machine-learning models")
    assert not ai.search("learning machines for neural tissue")


def test_only_keywords_leaves_the_rest_of_the_export_alone(tmp_path, monkeypatch, small):
    src, out = tmp_path / "map", tmp_path / "out"
    src.mkdir(), out.mkdir()
    monkeypatch.setattr(config, "KEYWORD_MAP_DIR", src)
    terms, links, behind, tide = keyword_map.build(sky(), WORDS, {}, {"model"})
    keyword_map.write_csv(src / "keyword_terms.csv", terms, keyword_map.TERM_FIELDS)
    keyword_map.write_csv(src / "keyword_links.csv", links, keyword_map.LINK_FIELDS)
    keyword_map.write_csv(src / "keyword_papers.csv", behind, keyword_map.PAPER_FIELDS)
    (src / "summary.json").write_text(json.dumps({"snapshot": "2026-10-14", **tide}), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"files": ["fields.csv", "meta.json"], "map": 1}), encoding="utf-8")
    (out / "fields.csv").write_text("untouched", encoding="utf-8")
    public_export.write_keywords_only(out)
    doc = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert doc["map"] == 1 and "keyword_terms.csv" in doc["files"]
    assert doc["constellation"]["snapshot"] == "2026-10-14"
    assert (out / "fields.csv").read_text(encoding="utf-8") == "untouched"
    assert "## fields.csv" in (out / "README.md").read_text(encoding="utf-8")
