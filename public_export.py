"""The public numbers, copied into a folder another repo can publish (Tidemark's data/).

    python public_export.py                          # writes outputs/public/
    python public_export.py --out ../tidemark-health/data

Only what anyone could rebuild from OpenAlex and the tracked seed goes out: yearly counts,
growth against baselines, trend shapes and their history, the backtest and the frozen
expectations it is scored against, and the field map's count-based metrics. Personal fit, the
entry score built from it, feasibility priors, signals and MVP notes never leave this repo.

Every file is written from an allowlist of columns (SCHEMA below), never by copying whole
rows, so a column added upstream stays private until someone adds it here on purpose. A final
check refuses to write anything whose column or key names look private. The same SCHEMA is
written out as README.md beside the data, so the documentation can't drift from the files.
"""
import argparse
import csv
import json
import re
import subprocess
from datetime import date
from pathlib import Path

import backtest_report
import baseline_growth
import config
import landscape
import trend_shapes

SCHEMA_VERSION = 1

# file name -> (what it holds, [(column, meaning)])
SCHEMA = {
    "yearly_counts.csv": (
        "Papers per publication year, 2010 on, at every level growth is compared against. "
        "OpenAlex articles and reviews in the Life and Health Sciences only.", [
            ("level", "medicine (every paper), ai_medicine (papers using any AI term), field "
                      "(a hand-picked watchlist field), term (a backtest term), check (one side of an "
                      "absorption check: an old word or the new word that may replace it) or "
                      "topic (an OpenAlex topic picked by the data, see topics.csv)"),
            ("id", "stable identifier within its level"),
            ("label", "human-readable name"),
            ("kind", "all = every matching paper; ai = only those that also use an AI term"),
            ("year", "publication year"),
            ("count", "number of papers (0 where OpenAlex found none)"),
            ("partial_year", "True for the current year, which is still filling up; never "
                             "compared with full years"),
            ("query", "the OpenAlex title-and-abstract search used, empty for all of medicine; "
                      "primary_topic.id:T... for a topic, counted by OpenAlex's own topic label"),
        ]),
    "growth.csv": (
        "Growth of each count over fixed windows, divided by the growth of its baseline. "
        "1.0 = kept pace with the level it belongs to, 2.0 = grew twice as fast.", [
            ("level", "as in yearly_counts.csv"),
            ("id", "as in yearly_counts.csv"),
            ("label", "as in yearly_counts.csv"),
            ("kind", "as in yearly_counts.csv"),
            ("baseline", "the id it is measured against: medicine or ai_medicine"),
            ("start", "first year of the window"),
            ("end", "last year of the window"),
            ("n_start", "papers in the start year"),
            ("n_end", "papers in the end year"),
            ("growth", "n_end / n_start; empty when n_start is below the minimum count"),
            ("baseline_growth", "the same ratio for the baseline"),
            ("excess", "growth / baseline_growth"),
            ("share_end", "n_end as a fraction of the baseline's papers in the end year"),
            ("note", "new = too few papers at the start to make a ratio but enough at the end; "
                     "too few = too few at both ends"),
        ]),
    "shapes.csv": (
        "The shape of each count's history, read from its share of its baseline year by year.", [
            ("level", "as in yearly_counts.csv"),
            ("id", "as in yearly_counts.csv"),
            ("label", "as in yearly_counts.csv"),
            ("kind", "as in yearly_counts.csv"),
            ("baseline", "as in growth.csv"),
            ("shape", "too few, emerging, s-curve, steady, absorbed, burst-plateau or fad"),
            ("takeoff", "first year the share reached a quarter of its peak"),
            ("peak_year", "year of the highest share"),
            ("share_vs_peak", "latest share as a fraction of the peak share"),
            ("papers_vs_peak", "latest papers as a fraction of the most papers in any year"),
            ("path", "how the shape read as of each year since 2013, changes only"),
        ]),
    "shape_history.csv": (
        "Every shape change seen by a scheduled refresh, appended, never rewritten.", [
            ("date", "date of the refresh that first saw it"),
            ("level", "as in yearly_counts.csv"),
            ("id", "as in yearly_counts.csv"),
            ("kind", "as in yearly_counts.csv"),
            ("shape", "the new shape"),
            ("previous", "the shape before; empty the first time a count was seen"),
        ]),
    "backtest.csv": (
        "The shape detector scored against expectations frozen before any count was fetched "
        "(backtest_terms.json). Misses stay as misses.", [
            ("id", "backtest term, as in yearly_counts.csv"),
            ("group", "kind of term, e.g. AI methods; AI methods are measured against AI in "
                      "medicine, the rest against all of medicine"),
            ("expect", "the shape expected in advance"),
            ("shape", "the shape detected today"),
            ("shape_ok", "True when they match"),
            ("rise", "the take-off year expected in advance, empty when none was expected"),
            ("takeoff", "the take-off year detected"),
            ("rise_ok", "True when within the tolerance in meta.json; empty when either is missing"),
            ("flagged", "first year the replay would have called it rising"),
            ("lead", "rise - flagged: years of warning (negative = late)"),
            ("path", "how the shape read as of each year"),
        ]),
    "fields.csv": (
        "The crowding/momentum map: count-based metrics for each mapped research field. "
        "Percentiles are among the mapped fields only (0-100).", [
            ("id", "field id, as in yearly_counts.csv level=field"),
            ("label", "field name"),
            ("momentum", "percentile of growth 2021-25 (all papers, AI papers, arXiv where "
                         "there are enough), averaged"),
            ("crowding", "percentile of AI papers in 2025"),
            ("whitespace", "percentile of all papers per AI paper in 2025; high can mean "
                           "'open' or 'limited'"),
            ("evidence_maturity", "percentile of randomised trials per paper"),
            ("growth", "papers 2025 / papers 2021"),
            ("ai_growth", "AI papers 2025 / AI papers 2021"),
            ("arxiv_growth", "arXiv growth adjusted for arXiv's own growth; empty with too few papers"),
            ("ai_share_2025", "AI papers / all papers in 2025"),
            ("rct_index", "randomised trials / papers in 2025"),
            ("opportunity", "0.45 momentum + 0.35 whitespace + 0.20 (100 - crowding); the "
                            "weights are hand-chosen"),
            ("quadrant", "where the field sits on the 2x2 map"),
            ("query", "the PubMed query that defines the field"),
        ]),
    "topics.csv": (
        "Every OpenAlex topic in the Life and Health Sciences with enough papers, ranked the same "
        "way with nobody choosing. Growth is over the last window in meta.json; percentiles are "
        "among these topics only (0-100).", [
            ("id", "OpenAlex topic id, e.g. T10001 (https://openalex.org/T10001)"),
            ("label", "OpenAlex's name for the topic"),
            ("subfield", "OpenAlex subfield the topic belongs to"),
            ("field", "OpenAlex field the topic belongs to"),
            ("n_start", "papers whose primary topic it is, first year of the window"),
            ("n_end", "the same, last year of the window"),
            ("growth", "n_end / n_start; empty when n_start is below the minimum count"),
            ("excess", "growth / growth of all of medicine over the same years"),
            ("ai_start", "of those papers, the ones using an AI term, first year"),
            ("ai_end", "the same, last year"),
            ("ai_growth", "ai_end / ai_start; empty when ai_start is below the minimum count"),
            ("ai_excess", "ai_growth / growth of all AI in medicine"),
            ("ai_share_end", "ai_end / n_end"),
            ("momentum", "percentile of growth and of AI growth, averaged where both exist"),
            ("crowding", "percentile of ai_end"),
            ("whitespace", "percentile of papers per AI paper in the last year"),
            ("quadrant", "where the topic sits on the 2x2 map, by the same rules as the fields"),
            ("picked", "why it was picked for yearly counts, e.g. '#3 by growth'; empty if not"),
        ]),
    "term_log.csv": (
        "Every addition to what is counted, with its date and reason: hand-picked watchlist "
        "fields and backtest terms (from landscape/term_log.csv) and topics entering or leaving "
        "the data-picked list (logged by topic_scan.py). Appended, never rewritten.", [
            ("date", "when it was added, changed or removed"),
            ("list", "watchlist (chosen by hand), backtest (chosen by hand to test the rules), "
                     "absorption-check (an old word and its possible replacement, chosen by "
                     "hand), data-picked (chosen by rank) or suggested (proposed by a visitor)"),
            ("id", "as in yearly_counts.csv"),
            ("label", "human-readable name"),
            ("action", "added, changed or removed"),
            ("reason", "why, in plain words"),
            ("source", "hand, topic_scan.py, or the link to the public suggestion"),
        ]),
    "keyword_terms.csv": (
        "The keyword constellation: OpenAlex keywords on the most AI-in-health papers in the last "
        "full year, plus the fastest growers. Spellings are merged and words that say nothing "
        "about the subject are left out; every such choice is in keyword_words.json.", [
            ("id", "stable identifier, used in the page's links"),
            ("label", "the keyword as shown"),
            ("group", "group found by community detection on the links; 1 has the most papers"),
            ("group_label", "a hand-written name for the group"),
            ("papers", "AI papers with this keyword, last year of the growth window"),
            ("papers_start", "the same, first year of the growth window"),
            ("growth", "papers / papers_start; empty when papers_start is below the minimum count"),
            ("excess", "growth / growth of all AI papers over the same years"),
            ("rising", "yes = grew at least twice as fast as AI in medicine; new = too few papers "
                       "at the start to compare"),
            ("why", "why it is on the map: its rank by papers, or among the fastest growers"),
            ("by_year", "papers per year, space-separated, for the years in meta.json"),
        ]),
    "keyword_links.csv": (
        "Pairs of keywords that share papers far more often than chance would give. A link means "
        "'studied together', never 'causes'.", [
            ("a", "id of one keyword"),
            ("b", "id of the other"),
            ("shared", "papers with both, over the link window in meta.json"),
            ("lift", "shared / the number expected if the two keywords were unrelated"),
            ("strength", "normalised pointwise mutual information, 0 to 1; ranks the links"),
            ("by_year", "papers with both per year, space-separated"),
        ]),
    "keyword_papers.csv": (
        "The two most cited papers behind each link, so it can be checked.", [
            ("a", "as in keyword_links.csv"),
            ("b", "as in keyword_links.csv"),
            ("paper", "OpenAlex id (https://openalex.org/W...)"),
            ("title", "title of the paper"),
            ("year", "publication year"),
        ]),
    "keyword_words.json": (
        "The hand choices behind the constellation, copied as is from paper-atlas's "
        "landscape/keyword_words.json: merged spellings, words left out and why, group names.", []),
    "absorption_checks.json": (
        "Pairs of counts that test whether a word is being absorbed by another, copied as is "
        "from paper-atlas's landscape/absorption_checks.json.", []),
    "backtest_terms.json": (
        "The frozen expectations, with the reason they were frozen and any logged amendments, "
        "copied as is from paper-atlas's landscape/backtest_terms.json.", []),
    "meta.json": (
        "When and from what this export was made, and every setting the numbers depend on.", []),
}

FIELD_METRICS = ["momentum", "crowding", "whitespace", "evidence_maturity", "growth",
                 "ai_growth", "arxiv_growth", "ai_share_2025", "rct_index"]

# Names that must never appear as a column or a JSON key in the export.
PRIVATE = re.compile(r"fit|entry|prior|feasib|signal|private|mvp|skill|owner|lens|email|key",
                     re.IGNORECASE)


def columns(name):
    return [c for c, _ in SCHEMA[name][1]]


def pick(rows, name):
    """Only the allowlisted columns, in schema order."""
    cols = columns(name)
    return [{c: r.get(c) for c in cols} for r in rows]


def read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def field_rows(doc):
    """Ranked, active fields with their public metrics; nothing from priors, fit or scores
    except opportunity, which only uses the metrics and the published weights."""
    rows = []
    for f in doc["fields"]:
        if f.get("status") != "active" or not f.get("metrics"):
            continue
        m = f["metrics"]
        rows.append({"id": f["id"], "label": f["label"],
                     **{k: m.get(k) for k in FIELD_METRICS},
                     "opportunity": opportunity(m, doc["meta"]["weights"]["opportunity"]),
                     "quadrant": f.get("quadrant"),
                     "query": (f.get("queries") or {}).get("pubmed", "")})
    return sorted(rows, key=lambda r: r["id"])


def opportunity(m, w):
    """Recomputed from the public metrics, so it can't carry anything personal by accident."""
    if None in (m.get("momentum"), m.get("whitespace"), m.get("crowding")):
        return None
    return round(w["momentum"] * m["momentum"] + w["whitespace"] * m["whitespace"]
                 + w["inverse_crowding"] * (100 - m["crowding"]), 2)


def term_log(src):
    """The hand log (tracked) and the data-picked log (written by runs), in date order."""
    rows = read_csv(config.TERM_LOG) + read_csv(src / "topic_log.csv")
    return sorted(rows, key=lambda r: r["date"])


def backtest_rows(series):
    terms = json.loads(config.BACKTEST_TERMS.read_text(encoding="utf-8"))["terms"]
    return backtest_report.results(series, terms, trend_shapes.last_full_year(series))


def commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True,
                             text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def meta(files, series, doc, today=None):
    return {
        "schema_version": SCHEMA_VERSION,
        "exported": (today or date.today()).isoformat(),
        "source": "https://github.com/ElvisHan2022/paper-atlas",
        "source_commit": commit(),
        "last_full_year": trend_shapes.last_full_year(series) if series else None,
        "files": sorted(files),
        "counts": {"database": "OpenAlex", "domains": "Life Sciences and Health Sciences",
                   "openalex_domain_ids": config.LANDSCAPE_OPENALEX_DOMAINS,
                   "types": config.YEARLY_COUNTS_TYPES, "years": list(config.YEARLY_COUNTS_YEARS),
                   "ai_terms": config.LANDSCAPE_AI_TERMS},
        "growth": {"windows": [list(w) for w in config.GROWTH_WINDOWS],
                   "min_count": config.GROWTH_MIN_COUNT},
        "shapes": {"emerging_years": config.SHAPE_EMERGING_YEARS,
                   "near_peak": config.SHAPE_NEAR_PEAK, "rise_ratio": config.SHAPE_RISE_RATIO,
                   "rise_span": config.SHAPE_RISE_SPAN, "hold": config.SHAPE_HOLD,
                   "settled": config.SHAPE_SETTLED, "fad_floor": config.SHAPE_FAD_FLOOR},
        "backtest": {"rise_tolerance": config.BACKTEST_RISE_TOLERANCE},
        "topics": {"min_papers": config.TOPIC_SCAN_MIN_PAPERS,
                   "picks": config.TOPIC_SCAN_PICKS,
                   "exclude_fields": config.TOPIC_SCAN_EXCLUDE_FIELDS,
                   "window": list(config.GROWTH_WINDOWS[-1])},
        "map": {"opportunity_weights": doc["meta"]["weights"]["opportunity"],
                "counts_source": doc["meta"].get("counts_source")},
    }


KEYWORD_TABLES = ["keyword_terms.csv", "keyword_links.csv", "keyword_papers.csv"]


def keyword_export(src=None):
    """The constellation's tables, word list and settings; empty when keyword_map.py hasn't run."""
    src = src or config.KEYWORD_MAP_DIR
    if not (src / "summary.json").exists():
        return {}, None
    summary = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    tables = {name: pick(read_csv(src / name), name) for name in KEYWORD_TABLES}
    words = json.loads(config.KEYWORD_MAP_WORDS.read_text(encoding="utf-8"))
    info = {"snapshot": summary["snapshot"], "papers": summary["papers"],
            "papers_by_year": summary["by_year"], "ai_growth": round(summary["growth"], 3),
            "years": list(config.KEYWORD_MAP_SPAN), "window": list(config.KEYWORD_MAP_WINDOW),
            "growth_window": list(config.GROWTH_WINDOWS[-1]),
            "terms": config.KEYWORD_MAP_TERMS, "risers": config.KEYWORD_MAP_RISERS,
            "riser_min": config.KEYWORD_MAP_RISER_MIN, "rising": config.KEYWORD_MAP_RISING,
            "link_min": config.KEYWORD_MAP_LINK_MIN, "link_lift": config.KEYWORD_MAP_LINK_LIFT,
            "links_per_term": config.KEYWORD_MAP_LINKS_PER_TERM,
            "link_min_per_year": config.KEYWORD_MAP_LINK_MIN / 3,
            "resolution": config.KEYWORD_MAP_RESOLUTION, "seed": config.KEYWORD_MAP_SEED}
    check_private(tables, {"words": words, "constellation": info})
    return {**tables, "keyword_words.json": words}, info


def write_keywords_only(out):
    """Add the constellation to an existing export without touching its other files."""
    export, info = keyword_export()
    if not export:
        raise SystemExit("no keyword map yet: run python snapshot_scan.py, then keyword_map.py")
    meta_path = out / "meta.json"
    doc = json.loads(meta_path.read_text(encoding="utf-8"))
    doc["files"] = sorted(set(doc["files"]) | set(export))
    doc["constellation"] = {**info, "exported": date.today().isoformat(), "source_commit": commit()}
    write(out, {**export, "meta.json": doc}, listed=doc["files"])
    return export


def readme(files):
    lines = ["# Tidemark data", "",
             "Exported by `public_export.py` in "
             "[paper-atlas](https://github.com/ElvisHan2022/paper-atlas); do not edit by hand. "
             "`meta.json` says when, from which commit, and with which settings.", "",
             "Every column below is on an allowlist; anything not listed never leaves paper-atlas.",
             ""]
    for name in sorted(files):
        what, cols = SCHEMA[name]
        lines += [f"## {name}", "", what, ""]
        if cols:
            lines += ["| Column | Meaning |", "|---|---|"]
            lines += [f"| `{c}` | {m} |" for c, m in cols]
            lines.append("")
    return "\n".join(lines)


def check_private(tables, extra_json):
    """Refuse to export if any column or key name looks personal."""
    names = {c for rows in tables.values() for r in rows[:1] for c in r}
    names |= set(json_keys(extra_json))
    bad = sorted(n for n in names if PRIVATE.search(n))
    if bad:
        raise ValueError(f"refusing to export private-looking names: {', '.join(bad)}")


def json_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from json_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from json_keys(v)


def write_csv(path, rows, name):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns(name))
        writer.writeheader()
        writer.writerows(rows)


def build(src_dir=None, doc=None, today=None):
    """{file name: rows or object}, everything checked and ready to write."""
    src = src_dir or config.YEARLY_COUNTS_DIR
    counts_path = src / "yearly_counts.csv"
    if not counts_path.exists():
        raise FileNotFoundError(f"{counts_path} not found: run python yearly_counts.py first")
    series, _ = baseline_growth.load(counts_path)
    doc = doc or landscape.current_doc()
    tables = {
        "yearly_counts.csv": pick(read_csv(counts_path), "yearly_counts.csv"),
        "growth.csv": pick(read_csv(src / "growth.csv"), "growth.csv"),
        "shapes.csv": pick(read_csv(src / "shapes.csv"), "shapes.csv"),
        "shape_history.csv": pick(read_csv(src / "shape_history.csv"), "shape_history.csv"),
        "backtest.csv": pick(backtest_rows(series), "backtest.csv"),
        "fields.csv": pick(field_rows(doc), "fields.csv"),
        "topics.csv": pick(read_csv(src / "topics.csv"), "topics.csv"),
        "term_log.csv": pick(term_log(src), "term_log.csv"),
    }
    tables = {k: v for k, v in tables.items() if v}
    terms = json.loads(config.BACKTEST_TERMS.read_text(encoding="utf-8"))
    checks = json.loads(config.ABSORPTION_CHECKS.read_text(encoding="utf-8"))
    words, constellation = keyword_export()
    files = list(tables) + ["absorption_checks.json", "backtest_terms.json", "meta.json", *words]
    info = meta(files, series, doc, today)
    if constellation:
        info["constellation"] = {**constellation, "exported": info["exported"],
                                 "source_commit": info["source_commit"]}
    check_private(tables, {"terms": terms, "checks": checks, "meta": info})
    return {**tables, **words, "absorption_checks.json": checks, "backtest_terms.json": terms,
            "meta.json": info}


def write(out, export, listed=None):
    out.mkdir(parents=True, exist_ok=True)
    for name, data in export.items():
        if name.endswith(".csv"):
            write_csv(out / name, data, name)
        else:
            (out / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    (out / "README.md").write_text(readme(listed or export), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(config.PUBLIC_EXPORT_DIR),
                    help="folder to write to, e.g. ../tidemark-health/data")
    ap.add_argument("--only-keywords", action="store_true",
                    help="add the keyword constellation to an export already in --out")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    inside = out == config.ROOT or config.ROOT in out.parents
    if inside and config.ROOT / "outputs" not in [out, *out.parents]:
        raise SystemExit(f"{out} is inside paper-atlas; export to outputs/ or another repo")
    if args.only_keywords:
        export = write_keywords_only(out)
    else:
        export = build()
        write(out, export)
    for name, data in export.items():
        print(f"  {name:22} {len(data) if isinstance(data, list) else '':>6}")
    print(f"Wrote the public export to {out}")


if __name__ == "__main__":
    main()
