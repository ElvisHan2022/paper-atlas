"""Which keywords of AI-in-health research belong together, counted from shared papers.

    python snapshot_scan.py     # first, once a quarter
    python keyword_map.py       # writes keyword_terms.csv, keyword_links.csv, keyword_papers.csv

Why: the 2x2 map says how fast each topic grows, but not how topics connect. OpenAlex gives each
paper about ten keywords, so two keywords on the same paper are a link nobody had to draw.

Rules, in order:
1. Spellings are merged ("LLMs" and "large language models"), and words that say nothing about
   the subject are left out (the search terms themselves, "risk factors", "accuracy"). Every
   merge and omission is listed with a reason in landscape/keyword_words.json.
2. The KEYWORD_MAP_TERMS keywords with the most papers in the last full year are kept, plus the
   KEYWORD_MAP_RISERS fastest growers. Nobody picks a keyword by hand.
3. Two keywords are linked when they share at least KEYWORD_MAP_LINK_MIN papers and at least
   KEYWORD_MAP_LINK_LIFT times as many as chance would give. "Lift" is that multiple: without
   it, every big keyword would look linked to every other.
4. Each keyword keeps its few strongest links (ranked by normalised pointwise mutual
   information, which balances lift against size), so the map stays readable.
5. Groups come from Louvain community detection on those links; only their names are written by
   hand.

A link means "often studied in the same paper", never "causes" or "works with".
"""
import collections
import csv
import itertools
import json
import math
import re

import networkx as nx

import config

TERM_FIELDS = ["id", "label", "group", "group_label", "papers", "papers_start", "growth",
               "excess", "rising", "why", "by_year"]
LINK_FIELDS = ["a", "b", "shared", "lift", "strength", "by_year"]
PAPER_FIELDS = ["a", "b", "paper", "title", "year"]


def fold(term):
    """One spelling for case, curly quotes and spacing; plurals are merged in merge_plurals."""
    return re.sub(r"\s+", " ", term.replace("\u2019", "'")).strip().lower()


def merge_plurals(names):
    """{plural: singular or the reverse}, towards whichever spelling is on more papers."""
    out = {}
    for name in names:
        plural = name + "s"
        if len(name) > 4 and plural in names:
            a, b = sorted((name, plural), key=lambda n: -names[n])
            out[b] = a
    return out


def load_words(path=None):
    words = json.loads((path or config.KEYWORD_MAP_WORDS).read_text(encoding="utf-8"))
    merge = {fold(s): fold(m["into"]) for m in words["merge"] for s in m["spellings"]}
    left_out = {fold(w) for block in words["left_out"] for w in block["words"]}
    return words, merge, left_out


def read_papers(path, topic_fields):
    """Papers outside farming and ecology (same exclusion as topic_scan.py), one per id."""
    seen = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if topic_fields.get(p["topic"]) not in config.TOPIC_SCAN_EXCLUDE_FIELDS:
                seen[p["id"]] = p
    return list(seen.values())


def clean_terms(papers, merge, left_out):
    """Set each paper's terms to merged spellings, without the words left out."""
    for p in papers:
        p["terms"] = {merge.get(fold(t), fold(t)) for t in p["terms"]}
    plural = merge_plurals(collections.Counter(t for p in papers for t in p["terms"]))
    for p in papers:
        terms = {plural.get(t, t) for t in p["terms"]}
        p["terms"] = {merge.get(t, t) for t in terms} - left_out
    return papers


def yearly(papers):
    out = collections.defaultdict(collections.Counter)
    for p in papers:
        for t in p["terms"]:
            out[t][p["year"]] += 1
    return out


def growth(counts, start, end):
    """None when the start year is too small for a ratio, as everywhere else in the chain."""
    return counts[end] / counts[start] if counts[start] >= config.GROWTH_MIN_COUNT else None


def choose(counts, start, end):
    """{term: why}: the biggest in the last full year, then the fastest growers."""
    ranked = sorted(counts, key=lambda t: (-counts[t][end], t))
    picked = {t: f"#{i} by papers" for i, t in enumerate(ranked[:config.KEYWORD_MAP_TERMS], 1)}
    rest = [t for t in ranked[config.KEYWORD_MAP_TERMS:]
            if counts[t][end] >= config.KEYWORD_MAP_RISER_MIN]
    # too few papers at the start to make a ratio: treat the start as the minimum count, which
    # understates the growth of new words rather than inventing a huge one
    speed = {t: counts[t][end] / max(counts[t][start], config.GROWTH_MIN_COUNT) for t in rest}
    for i, t in enumerate(sorted(rest, key=lambda t: (-speed[t], t))[:config.KEYWORD_MAP_RISERS], 1):
        picked[t] = f"#{i} riser"
    return picked


def link_stats(papers, terms, window):
    """{(a, b): shared, lift, strength} over the window, before any cut-off."""
    inside = [p for p in papers if window[0] <= p["year"] <= window[1]]
    single, pair, n = collections.Counter(), collections.Counter(), len(inside)
    for p in inside:
        mine = sorted(p["terms"] & terms)
        single.update(mine)
        pair.update(itertools.combinations(mine, 2))
    out = {}
    for (a, b), shared in pair.items():
        lift = shared * n / (single[a] * single[b])
        # the most a pair can score is 1 (never apart); log scale so huge lifts don't dominate
        strength = math.log(lift) / -math.log(shared / n) if shared < n else 1.0
        out[a, b] = {"shared": shared, "lift": lift, "strength": strength}
    return out


def keep_links(stats):
    good = {k: v for k, v in stats.items() if v["shared"] >= config.KEYWORD_MAP_LINK_MIN
            and v["lift"] >= config.KEYWORD_MAP_LINK_LIFT}
    mine = collections.defaultdict(list)
    for (a, b), v in good.items():
        mine[a].append((-v["strength"], a, b))
        mine[b].append((-v["strength"], a, b))
    kept = {(a, b) for links in mine.values()
            for _, a, b in sorted(links)[:config.KEYWORD_MAP_LINKS_PER_TERM]}
    return {k: good[k] for k in sorted(kept)}


def join_small(found, g):
    """A group of two or three keywords is noise on a map: fold it into its closest neighbour."""
    while len(found) > 1:
        small = min(found, key=lambda c: (len(c), min(c)))
        if len(small) >= config.KEYWORD_MAP_GROUP_MIN:
            break
        def pull(other):
            return sum(g[a][b]["weight"] for a in small for b in g[a] if b in other)
        rest = [c for c in found if c is not small]
        best = max(rest, key=lambda c: (pull(c), min(c)))
        if not pull(best):      # an island with no links out stays as it is
            break
        best |= small
        found = rest
    return found


def groups_of(links, counts, end):
    """{term: group number}, 1 = the group with the most papers in the last full year."""
    g = nx.Graph()
    g.add_weighted_edges_from((a, b, v["strength"]) for (a, b), v in links.items())
    found = nx.community.louvain_communities(g, weight="weight", seed=config.KEYWORD_MAP_SEED,
                                             resolution=config.KEYWORD_MAP_RESOLUTION)
    found = join_small([set(c) for c in found], g)
    found = sorted(found, key=lambda c: (-sum(counts[t][end] for t in c), min(c)))
    return {t: i for i, c in enumerate(found, 1) for t in c}


def group_name(members, names):
    """The hand-written name whose anchor word is in the group; a rerun can't mislabel silently."""
    hits = [n["name"] for n in names if fold(n["anchor"]) in members]
    return hits[0] if len(hits) == 1 else ""


def slug(term):
    return re.sub(r"[^a-z0-9]+", "-", term).strip("-")


def examples(papers, links, window, each=2):
    """The most cited papers behind each link, so a reader can check it."""
    best = collections.defaultdict(list)
    for p in papers:
        if window[0] <= p["year"] <= window[1] and p["title"]:
            for pair in itertools.combinations(sorted(p["terms"]), 2):
                if pair in links:
                    best[pair].append((-p["cited"], p["id"], p))
    rows = []
    for (a, b), found in sorted(best.items()):
        for _, _, p in sorted(found, key=lambda x: x[:2])[:each]:
            title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", p["title"])).strip()
            rows.append({"a": slug(a), "b": slug(b), "paper": p["id"], "title": title,
                         "year": p["year"]})
    return rows


def build(papers, words, merge, left_out):
    first, last = config.KEYWORD_MAP_SPAN
    start, end = config.GROWTH_WINDOWS[-1]
    papers = clean_terms(papers, merge, left_out)
    counts = yearly(papers)
    tide = collections.Counter(p["year"] for p in papers)
    tide_growth = growth(tide, start, end) or 1
    picked = choose(counts, start, end)
    stats = link_stats(papers, set(picked), config.KEYWORD_MAP_WINDOW)
    links = keep_links(stats)
    groups = groups_of(links, counts, end)
    members = collections.defaultdict(set)
    for t, g in groups.items():
        members[g].add(t)
    labels = words["labels"]
    years = range(first, last + 1)
    terms = []
    for t, why in picked.items():
        if t not in groups:      # nothing links to it strongly enough to place it
            continue
        ratio = growth(counts[t], start, end)
        excess = ratio / tide_growth if ratio else None
        new = ratio is None
        terms.append({
            "id": slug(t), "label": labels.get(t, t[0].upper() + t[1:]), "group": groups[t],
            "group_label": group_name(members[groups[t]], words["groups"]),
            "papers": counts[t][end], "papers_start": counts[t][start],
            "growth": round(ratio, 2) if ratio else "", "excess": round(excess, 2) if excess else "",
            "rising": "new" if new else "yes" if excess >= config.KEYWORD_MAP_RISING else "",
            "why": why, "by_year": " ".join(str(counts[t][y]) for y in years)})
    shared = collections.defaultdict(collections.Counter)
    for p in papers:
        for pair in itertools.combinations(sorted(p["terms"] & set(groups)), 2):
            if pair in links:
                shared[pair][p["year"]] += 1
    link_rows = [{"a": slug(a), "b": slug(b), "shared": v["shared"], "lift": round(v["lift"], 1),
                  "strength": round(v["strength"], 3),
                  "by_year": " ".join(str(shared[a, b][y]) for y in years)}
                 for (a, b), v in links.items()]
    return terms, link_rows, examples(papers, links, config.KEYWORD_MAP_WINDOW), {
        "papers": len(papers), "by_year": {y: tide[y] for y in years}, "growth": tide_growth}


def write_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    src = config.KEYWORD_MAP_DIR
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    words, merge, left_out = load_words()
    papers = read_papers(src / "papers.jsonl", manifest["topic_fields"])
    terms, links, papers_behind, tide = build(papers, words, merge, left_out)
    write_csv(src / "keyword_terms.csv", terms, TERM_FIELDS)
    write_csv(src / "keyword_links.csv", links, LINK_FIELDS)
    write_csv(src / "keyword_papers.csv", papers_behind, PAPER_FIELDS)
    (src / "summary.json").write_text(json.dumps(
        {"snapshot": manifest["snapshot"], **tide}, indent=1), encoding="utf-8")
    print(f"{tide['papers']:,} papers, tide x{tide['growth']:.2f}; {len(terms)} keywords, "
          f"{len(links)} links")
    for g in sorted({t["group"] for t in terms}):
        mine = [t for t in terms if t["group"] == g]
        name = mine[0]["group_label"] or "NO NAME: add one to keyword_words.json"
        print(f"  {g} {name}: {', '.join(t['label'] for t in mine)}")


if __name__ == "__main__":
    main()
