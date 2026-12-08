"""Yearly paper counts from 2010 at every level we compare growth against.

    python yearly_counts.py          # re-ranks every topic (topic_scan.py), writes
                                     # data/yearly_counts/yearly_counts.csv, then growth,
                                     # shapes (logging any change) and the backtest report

Levels, all from OpenAlex articles and reviews in the Life and Health Sciences (datasets,
abstracts and peer-review records are left out: their numbers jump with indexing, not research):
  medicine     every paper, the growth of the literature itself
  ai_medicine  papers using any of the AI terms
  field        each landscape field, all papers and AI papers
  term         each backtest term, fixed in landscape/backtest_terms.json before counting
  check        each absorption check (landscape/absorption_checks.json): an old word and the
                 new word that may be replacing it, all papers and AI papers
  topic        each data-picked OpenAlex topic (topic_scan.py), counted by primary topic
                 rather than by a phrase, all papers and AI papers

The last year is partial, so it is marked and never compared with full years. Run on a schedule
(weekly or monthly): every run re-reads the whole history, so a term turning from s-curve to
absorbed or fad shows up in shape_history.csv the first time the counts show it.
"""
import csv
import json
import os
import re
from datetime import date

import backtest_report
import baseline_growth
import config
import fetch
import refresh_counts
import sources
import topic_scan
import trend_shapes

FIELDS = ["level", "id", "label", "kind", "year", "count", "partial_year", "query"]


TOPIC_QUERY = re.compile(r"^primary_topic\.id:(T\d+)(?: AND (.+))?$")


def params(terms=None, years=config.YEARLY_COUNTS_YEARS):
    """OpenAlex group-by-year filter; no terms counts every paper in the domains. A topic query
    ("primary_topic.id:T123", optionally "AND (AI terms)") filters by topic instead of words."""
    parts = []
    topic = TOPIC_QUERY.match(terms or "")
    if topic:
        parts.append(f"primary_topic.id:{topic.group(1)}")
        terms = topic.group(2)
    if terms:
        parts.append(f"title_and_abstract.search:{terms}")
    parts += [f"publication_year:{years[0]}-{years[1]}",
              f"primary_topic.domain.id:{config.LANDSCAPE_OPENALEX_DOMAINS}",
              f"type:{config.YEARLY_COUNTS_TYPES}"]
    p = {"filter": ",".join(parts), "group_by": "publication_year"}
    if os.getenv("OPENALEX_EMAIL"):
        p["mailto"] = os.getenv("OPENALEX_EMAIL")
    if os.getenv("OPENALEX_API_KEY"):   # since Feb 2026 a free key raises the daily budget
        p["api_key"] = os.getenv("OPENALEX_API_KEY")
    return p


def by_year(terms=None):
    data = fetch.cached_get(sources.OPENALEX, params(terms), "json", 0.2,
                            max_age_days=config.LANDSCAPE_COUNTS_MAX_AGE_DAYS)
    return refresh_counts.parse_group_by(data)


def with_ai(terms):
    if TOPIC_QUERY.match(terms):
        return f"{terms} AND ({refresh_counts.ai_terms()})"
    return f"({terms}) AND ({refresh_counts.ai_terms()})"


def rows_for(level, id_, label, kind, query, counts, years=config.YEARLY_COUNTS_YEARS,
             today=None):
    """One row per year in the window, zero-filled, the current year marked partial."""
    this_year = (today or date.today()).year
    return [{"level": level, "id": id_, "label": label, "kind": kind, "year": y,
             "count": counts.get(y, 0), "partial_year": y >= this_year, "query": query or ""}
            for y in range(years[0], years[1] + 1)]


def plan():
    """Every count to fetch: (level, id, label, kind, query)."""
    ai = refresh_counts.ai_terms()
    jobs = [("medicine", "medicine", "All of medicine", "all", None),
            ("ai_medicine", "ai_medicine", "AI in medicine", "all", ai)]
    seed = refresh_counts.seed_queries()
    fields = json.loads((config.LANDSCAPE_SEED_DIR / "fields.json").read_text(encoding="utf-8"))
    for f in fields["fields"]:
        pubmed = (f.get("queries") or {}).get("pubmed")
        if f.get("status") != "active" or not pubmed:
            continue
        q = seed.get(f["id"], {}).get("openalex") or refresh_counts.openalex_terms(pubmed)
        jobs += [("field", f["id"], f["label"], "all", q),
                 ("field", f["id"], f["label"], "ai", with_ai(q))]
    terms = json.loads(config.BACKTEST_TERMS.read_text(encoding="utf-8"))["terms"]
    jobs += [("term", t["id"], t["query"].replace('"', ""), "all", t["query"]) for t in terms]
    checks = json.loads(config.ABSORPTION_CHECKS.read_text(encoding="utf-8"))["checks"]
    for c in checks:
        jobs += [("check", c["id"], c["label"], "all", c["query"]),
                 ("check", c["id"], c["label"], "ai", with_ai(c["query"]))]
    for tid, p in topic_picks().items():
        q = f"primary_topic.id:{tid}"
        jobs += [("topic", tid, p["label"], "all", q), ("topic", tid, p["label"], "ai", with_ai(q))]
    return jobs


def topic_picks():
    """The data-picked topics from the last topic_scan.py run, or none before the first."""
    path = config.YEARLY_COUNTS_DIR / "topic_picks.json"
    return json.loads(path.read_text(encoding="utf-8"))["picks"] if path.exists() else {}


def main():
    try:   # re-rank every topic first, so this run counts the current data-picked topics
        topic_scan.main()
    except Exception as e:   # the previous picks are still counted
        print(f"  topic scan failed ({e}); counting the previous picks")
    rows, failed = [], []
    jobs = plan()
    for i, (level, id_, label, kind, query) in enumerate(jobs, 1):
        try:
            counts = by_year(query)
        except Exception as e:   # one bad query shouldn't lose the rest
            failed.append(id_)
            print(f"  {id_} ({kind}): failed ({e})")
            continue
        rows += rows_for(level, id_, label, kind, query, counts)
        print(f"  [{i}/{len(jobs)}] {level:11} {id_:24} {kind:3} "
              f"2015 {counts.get(2015, 0):>8,}  2025 {counts.get(2025, 0):>8,}")
    config.YEARLY_COUNTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.YEARLY_COUNTS_DIR / "yearly_counts.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}" + (f"; failed: {', '.join(failed)}" if failed else ""))
    if failed:
        return   # shapes from a partial set would log false changes
    baseline_growth.main()
    trend_shapes.main()
    backtest_report.main()


if __name__ == "__main__":
    main()
