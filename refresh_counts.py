"""Refresh each field's paper counts from OpenAlex and arXiv, then rescore the landscape.

    python refresh_counts.py                    # both sources
    python refresh_counts.py --source openalex  # or just one: openalex | arxiv

OpenAlex: for every active field it counts works per year whose title or abstract matches the
field's query, with and without the AI terms, in the Life and Health Sciences only. Once every
active field has OpenAlex counts, scoring switches to them (percentiles only compare counts
from the same source). RCT counts still come from the PubMed seed.

arXiv: it counts the field's papers in 2021 and 2025 and divides by arXiv's own growth, so a
field only scores as growing when it outgrows arXiv as a whole. This becomes momentum's third
part for every field with enough papers (config.LANDSCAPE_ARXIV_MIN_PAPERS).

Queries written in the tracked seed (queries.openalex, queries.arxiv) win over ones stored in
the live copy, so fixing a query in landscape/fields.json fixes it on the next refresh.
"""
import argparse
import json
import os
import re

import config
import fetch
import landscape
import sources


def openalex_terms(pubmed_query):
    """PubMed syntax to OpenAlex search text: drop [MeSH Terms] tags, and commas, which
    OpenAlex reads as the start of the next filter. Only a fallback: MeSH headings are not
    words authors write, so MeSH-based fields carry their own queries.openalex in the seed."""
    text = re.sub(r"\[[^\]]*\]", "", pubmed_query or "").replace(",", " ")
    return re.sub(r"\s+", " ", text).strip()


def ai_terms():
    return " OR ".join(f'"{t}"' for t in config.LANDSCAPE_AI_TERMS)


def seed_queries():
    """{field id: queries} from the tracked seed, the source of truth for query text."""
    seed = landscape.load_fields(config.LANDSCAPE_SEED_DIR / "fields.json")
    return {f["id"]: f.get("queries") or {} for f in seed["fields"]}


def query_for(field, key, seed):
    """The seed's query for this source, else the live copy's, else None."""
    return seed.get(field["id"], {}).get(key) or (field.get("queries") or {}).get(key)


# ---- OpenAlex ----

def count_params(terms, years=config.LANDSCAPE_YEARS):
    params = {"filter": f"title_and_abstract.search:{terms},"
                        f"publication_year:{years[0]}-{years[1]},"
                        f"primary_topic.domain.id:{config.LANDSCAPE_OPENALEX_DOMAINS}",
              "group_by": "publication_year"}
    if os.getenv("OPENALEX_EMAIL"):      # OpenAlex's faster "polite pool"
        params["mailto"] = os.getenv("OPENALEX_EMAIL")
    return params


def parse_group_by(data):
    """{year: count} from an OpenAlex group_by=publication_year response."""
    return {int(g["key"]): int(g["count"]) for g in (data or {}).get("group_by") or []
            if str(g.get("key", "")).isdigit()}


def counts_for(terms):
    data = fetch.cached_get(sources.OPENALEX, count_params(terms), "json", 0.2,
                            max_age_days=config.LANDSCAPE_COUNTS_MAX_AGE_DAYS)
    return parse_group_by(data)


def observation(by_year, ai_by_year):
    return {"n2021": by_year.get(2021, 0), "n2025": by_year.get(2025, 0),
            "ai2021": ai_by_year.get(2021, 0), "ai2025": ai_by_year.get(2025, 0),
            "by_year": {str(k): v for k, v in sorted(by_year.items())},
            "ai_by_year": {str(k): v for k, v in sorted(ai_by_year.items())}}


def refresh_openalex(doc, seed):
    done = []
    for f in doc["fields"]:
        pubmed = (f.get("queries") or {}).get("pubmed")
        if f.get("status") != "active" or not pubmed:
            continue
        terms = query_for(f, "openalex", seed) or openalex_terms(pubmed)
        f["queries"]["openalex"] = terms
        ai_query = f"({terms}) AND ({ai_terms()})"
        try:
            obs = observation(counts_for(terms), counts_for(ai_query))
        except Exception as e:   # one bad query shouldn't lose the rest
            print(f"  {f['id']}: failed ({e})")
            continue
        landscape.append_observation(f["id"], obs, source="openalex", kind="bibliometric",
                                     query=terms, ai_query=ai_query,
                                     domains=config.LANDSCAPE_OPENALEX_DOMAINS)
        done.append(f["id"])
        print(f"  {f['id']}: {obs['n2021']} -> {obs['n2025']} papers, "
              f"AI {obs['ai2021']} -> {obs['ai2025']}")
    return done


# ---- arXiv ----

def parse_total(xml):
    """Result count from an arXiv API answer. The API reports a wrong total when asked for
    zero results, so arxiv_count always asks for one."""
    m = re.search(r"<opensearch:totalResults[^>]*>(\d+)<", xml or "")
    if not m:
        raise ValueError("no totalResults in the arXiv answer")
    return int(m.group(1))


def arxiv_count(query, year):
    """Papers submitted in `year` matching the query; query=None counts all of arXiv."""
    dates = f"submittedDate:[{year}01010000 TO {year}12312359]"
    full = f"({query}) AND {dates}" if query else dates
    xml = fetch.cached_get(sources.ARXIV, {"search_query": full, "max_results": 1}, "text", 3.0,
                           max_age_days=config.LANDSCAPE_COUNTS_MAX_AGE_DAYS)
    return parse_total(xml)


def arxiv_observation(n_old, n_new, total_old, total_new):
    """Share-adjusted growth: the field's share of arXiv in the later year over its share in
    the earlier one. Counts are floored at 1 so a field absent in 2021 still gets a ratio."""
    adj = (max(n_new, 1) / total_new) / (max(n_old, 1) / total_old)
    old, new = config.LANDSCAPE_ARXIV_YEARS
    return {f"arxiv_{old}": n_old, f"arxiv_{new}": n_new,
            f"arxiv_total_{old}": total_old, f"arxiv_total_{new}": total_new,
            f"share_adj_{new}_vs_{old}": round(adj, 2)}


def refresh_arxiv(doc, seed):
    old, new = config.LANDSCAPE_ARXIV_YEARS
    totals = (arxiv_count(None, old), arxiv_count(None, new))
    print(f"  all of arXiv: {totals[0]} -> {totals[1]} papers")
    done = []
    for f in doc["fields"]:
        query = query_for(f, "arxiv", seed)
        if f.get("status") != "active" or not query:
            continue
        f["queries"]["arxiv"] = query
        try:
            obs = arxiv_observation(arxiv_count(query, old), arxiv_count(query, new), *totals)
        except Exception as e:
            print(f"  {f['id']}: failed ({e})")
            continue
        landscape.append_observation(f["id"], obs, source="arxiv_api", kind="bibliometric",
                                     query=query)
        done.append(f["id"])
        print(f"  {f['id']}: arXiv {obs[f'arxiv_{old}']} -> {obs[f'arxiv_{new}']}, "
              f"share-adjusted x{obs[f'share_adj_{new}_vs_{old}']}")
    return done


REFRESHERS = {"openalex": refresh_openalex, "arxiv": refresh_arxiv}


def main(source):
    names = list(REFRESHERS) if source == "all" else [source]
    landscape.ensure_live()
    doc = landscape.load_fields()
    old = json.loads(json.dumps(doc))
    seed = seed_queries()
    for name in names:
        print(f"{name}:")
        done = REFRESHERS[name](doc, seed)
        print(f"Refreshed {len(done)} fields from {name}.")
    landscape.rescore(doc)
    landscape.log_changes(old, doc, cause=f"refresh_counts {source}")
    landscape.save_fields(doc)
    import landscape_report
    landscape_report.write_reports(doc)
    print(f"Scoring now uses {doc['meta'].get('counts_source')} counts.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default="all", choices=["all", *REFRESHERS])
    main(ap.parse_args().source)
