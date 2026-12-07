"""Rank every OpenAlex topic in the Life and Health Sciences by growth against its baseline.

    python topic_scan.py     # writes data/yearly_counts/topics.csv and topic_picks.json,
                             # appends entries and exits to topic_log.csv

Why: the 26 landscape fields were chosen by hand, so the fields that look "hot" partly reflect
whoever chose them. OpenAlex already sorts every paper into one of about 4,500 topics with its
own classifier. Ranking all of them the same way, with nobody choosing, gives a map whose picks
come from the data. The hand-chosen fields stay, labelled as a watchlist.

Same rules as the rest of the chain: articles and reviews in the Life and Health Sciences,
growth over the last GROWTH_WINDOWS window divided by the growth of all of medicine (all papers)
or of AI in medicine (AI papers). Each topic is counted by its primary topic, so a paper is
counted once. Fields in TOPIC_SCAN_EXCLUDE_FIELDS (farming and ecology, which OpenAlex files
under Life Sciences) are left out of the ranking. Topics need TOPIC_SCAN_MIN_PAPERS papers in the last year to be ranked, and
GROWTH_MIN_COUNT in the first year to get a ratio ("new" otherwise, as in growth.csv).

The top TOPIC_SCAN_PICKS by growth and by AI growth become data-picked topics: yearly_counts.py
counts them every year from 2010 and they get shapes like everything else. A topic entering or
leaving the picks is logged with the date and the rank that put it there, never silently.

Cost: about 4 group-by pages per year for all papers (list requests, cheap) and as many for AI
papers (search requests). Set OPENALEX_API_KEY in .env for the free key's larger daily budget.
"""
import bisect
import csv
import json
import os
from datetime import date

import baseline_growth
import config
import fetch
import landscape
import refresh_counts
import sources

TOPIC_FIELDS = ["id", "label", "subfield", "field", "n_start", "n_end", "growth", "excess",
                "ai_start", "ai_end", "ai_growth", "ai_excess", "ai_share_end", "momentum",
                "crowding", "whitespace", "quadrant", "picked"]
LOG_FIELDS = ["date", "list", "id", "label", "action", "reason", "source"]


def api_params(p):
    """The free key, when set, raises the daily budget; it is read from .env, never stored."""
    if os.getenv("OPENALEX_API_KEY"):
        p["api_key"] = os.getenv("OPENALEX_API_KEY")
    return p


def filters(year, ai=False):
    parts = [f"title_and_abstract.search:{refresh_counts.ai_terms()}"] if ai else []
    parts += [f"publication_year:{year}",
              f"primary_topic.domain.id:{config.LANDSCAPE_OPENALEX_DOMAINS}",
              f"type:{config.YEARLY_COUNTS_TYPES}"]
    return ",".join(parts)


def short_id(key):
    """https://openalex.org/T10001 -> T10001."""
    return str(key).rstrip("/").rsplit("/", 1)[-1]


def parse_topics_page(data):
    """({topic id: (name, count)}, total works matching, next cursor) from one group-by page."""
    groups = {short_id(g["key"]): (g.get("key_display_name") or "", int(g["count"]))
              for g in (data or {}).get("group_by") or [] if g.get("key")}
    meta = (data or {}).get("meta") or {}
    return groups, int(meta.get("count") or 0), meta.get("next_cursor")


def by_topic(year, ai=False):
    """Every topic's papers in one year, paging through the group-by with a cursor."""
    out, total, cursor = {}, 0, "*"
    for _ in range(config.TOPIC_SCAN_MAX_PAGES):
        p = api_params({"filter": filters(year, ai), "group_by": "primary_topic.id",
                        "per_page": 200, "cursor": cursor})
        data = fetch.cached_get(sources.OPENALEX, p, "json", 0.2,
                                max_age_days=config.LANDSCAPE_COUNTS_MAX_AGE_DAYS)
        groups, count, cursor = parse_topics_page(data)
        out.update(groups)
        total = max(total, count)
        if not cursor or not groups:
            break
    return out, total


def parse_topic_meta(data):
    """{topic id: (subfield, field)} from one page of /topics."""
    return {short_id(t["id"]): ((t.get("subfield") or {}).get("display_name", ""),
                                (t.get("field") or {}).get("display_name", ""))
            for t in (data or {}).get("results") or []}, ((data or {}).get("meta") or {}).get("next_cursor")


def topic_meta():
    """Subfield and field names, so a topic reads with its context (free list requests)."""
    out, cursor = {}, "*"
    for _ in range(config.TOPIC_SCAN_MAX_PAGES):
        p = api_params({"filter": f"domain.id:{config.LANDSCAPE_OPENALEX_DOMAINS}",
                        "select": "id,display_name,subfield,field", "per_page": 200,
                        "cursor": cursor})
        data = fetch.cached_get("https://api.openalex.org/topics", p, "json", 0.2,
                                max_age_days=30)
        page, cursor = parse_topic_meta(data)
        out.update(page)
        if not cursor or not page:
            break
    return out


def pct(values):
    """Percentile rank 0-100 with ties averaged, as pandas' rank(pct=True) gives."""
    ordered = sorted(v for v in values.values() if v is not None)
    out = {}
    for k, v in values.items():
        if v is None:
            out[k] = None
            continue
        below, upto = bisect.bisect_left(ordered, v), bisect.bisect_right(ordered, v)
        out[k] = round((below + (upto - below + 1) / 2) / len(ordered) * 100, 1)
    return out


def rank_topics(start, end, ai_start, ai_end, totals, meta=None,
                min_papers=config.TOPIC_SCAN_MIN_PAPERS, picks=config.TOPIC_SCAN_PICKS,
                exclude=tuple(config.TOPIC_SCAN_EXCLUDE_FIELDS)):
    """One row per eligible topic, with growth against the baselines, ranks and the picks.

    start/end/ai_start/ai_end: {topic id: (name, count)}; totals: baseline papers per year as
    {"medicine": (n_start, n_end), "ai_medicine": (n_start, n_end)}."""
    meta = meta or {}
    rows = {}
    for tid, (name, n1) in end.items():
        if n1 < min_papers or meta.get(tid, ("", ""))[1] in exclude:
            continue
        n0 = start.get(tid, (name, 0))[1]
        a0, a1 = ai_start.get(tid, (name, 0))[1], ai_end.get(tid, (name, 0))[1]
        g = baseline_growth.compare({0: n0, 1: n1}, {0: totals["medicine"][0],
                                                     1: totals["medicine"][1]}, 0, 1)
        ga = baseline_growth.compare({0: a0, 1: a1}, {0: totals["ai_medicine"][0],
                                                      1: totals["ai_medicine"][1]}, 0, 1)
        sub, fld = meta.get(tid, ("", ""))
        rows[tid] = {"id": tid, "label": name, "subfield": sub, "field": fld,
                     "n_start": n0, "n_end": n1, "growth": g["growth"], "excess": g["excess"],
                     "ai_start": a0, "ai_end": a1, "ai_growth": ga["growth"],
                     "ai_excess": ga["excess"], "ai_share_end": round(a1 / n1, 4)}
    # momentum: growth of all papers and of AI papers, each ranked, averaged where both exist
    p_all = pct({k: r["growth"] for k, r in rows.items()})
    p_ai = pct({k: r["ai_growth"] for k, r in rows.items()})
    crowd = pct({k: r["ai_end"] for k, r in rows.items()})
    white = pct({k: r["n_end"] / max(r["ai_end"], 1) for k, r in rows.items()})
    for k, r in rows.items():
        parts = [v for v in (p_all[k], p_ai[k]) if v is not None]
        r["momentum"] = round(sum(parts) / len(parts), 1) if parts else None
        r["crowding"], r["whitespace"] = crowd[k], white[k]
        r["quadrant"] = (landscape.classify(r["momentum"], r["crowding"], r["whitespace"])
                         if r["momentum"] is not None else "")
        r["picked"] = ""
    for kind, col in (("growth", "excess"), ("ai growth", "ai_excess")):
        ranked = sorted((r for r in rows.values() if r[col] is not None), key=lambda r: -r[col])
        for i, r in enumerate(ranked[:picks], 1):
            r["picked"] = "; ".join(filter(None, [r["picked"], f"#{i} by {kind}"]))
    return sorted(rows.values(), key=lambda r: -(r["excess"] or 0))


def picks_of(rows):
    return {r["id"]: {"label": r["label"], "why": r["picked"]} for r in rows if r["picked"]}


def log_pick_changes(old, new, path, window, today=None):
    """Append an entry for every topic that entered or left the picks; return them."""
    day = (today or date.today()).isoformat()
    span = f"{window[0]}-{window[1]}"
    entries = [{"date": day, "list": "data-picked", "id": t, "label": new[t]["label"],
                "action": "added", "reason": f"{new[t]['why']}, {span}, against its baseline",
                "source": "topic_scan.py"} for t in sorted(set(new) - set(old))]
    entries += [{"date": day, "list": "data-picked", "id": t, "label": old[t]["label"],
                 "action": "removed", "reason": f"no longer in the top {config.TOPIC_SCAN_PICKS} "
                 f"by growth or AI growth, {span}", "source": "topic_scan.py"}
                for t in sorted(set(old) - set(new))]
    new_file = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(entries)
    return entries


def main():
    window = config.GROWTH_WINDOWS[-1]
    s, e = window
    counts = {}
    for key, year, ai in (("start", s, False), ("end", e, False),
                          ("ai_start", s, True), ("ai_end", e, True)):
        counts[key] = by_topic(year, ai)
        print(f"  {key:8} {year}: {len(counts[key][0]):>5} topics, {counts[key][1]:>9,} papers")
    totals = {"medicine": (counts["start"][1], counts["end"][1]),
              "ai_medicine": (counts["ai_start"][1], counts["ai_end"][1])}
    rows = rank_topics(counts["start"][0], counts["end"][0], counts["ai_start"][0],
                       counts["ai_end"][0], totals, topic_meta())
    out_dir = config.YEARLY_COUNTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "topics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TOPIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    picks_path = out_dir / "topic_picks.json"
    old = json.loads(picks_path.read_text(encoding="utf-8"))["picks"] if picks_path.exists() else {}
    new = picks_of(rows)
    changes = log_pick_changes(old, new, out_dir / "topic_log.csv", window)
    picks_path.write_text(json.dumps({"date": date.today().isoformat(), "window": list(window),
                                      "picks": new}, indent=2) + "\n", encoding="utf-8")
    print(f"Ranked {len(rows)} topics; {len(new)} picked, {len(changes)} entered or left. "
          f"Top by growth against all of medicine (x{totals['medicine'][1] / totals['medicine'][0]:.2f}):")
    for r in rows[:15]:
        print(f"  {r['excess'] or 0:>6.2f}  {r['label'][:60]:60} {r['quadrant']}")


if __name__ == "__main__":
    main()
