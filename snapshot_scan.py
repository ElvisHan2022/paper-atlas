"""Every AI-in-health paper and its keywords, read from OpenAlex's own snapshot (CC0).

    python snapshot_scan.py                  # about 750 GB read, nothing large kept on disk
    python snapshot_scan.py --workers 6      # restartable: finished parts are skipped

Why the snapshot and not the API: the keyword map needs which words share a paper, for every
paper, which would be tens of thousands of API pages. The snapshot is the same database as one
set of public files. Only the columns needed are read, and only matching papers are kept.

Same rules as every other count here: articles and reviews, Life and Health Sciences, and an AI
paper is one whose title or abstract uses one of LANDSCAPE_AI_TERMS. The match is a regex over
the rebuilt abstract rather than OpenAlex's search index, so totals differ slightly from
yearly_counts.csv; keyword_map.py prints the two side by side.

Needs pyarrow (parquet reader), which is not in environment.yml; it is only used here.
Writes data/keyword_map/papers.jsonl (one paper a line) and manifest.json (snapshot date).
"""
import argparse
import gzip
import io
import json
import re
import time
from multiprocessing import Pool

import requests

import config

BASE = "https://openalex.s3.amazonaws.com/"
CHEAP = ["publication_year", "type", "primary_topic.domain.id"]
FULL = ["id", "title", "abstract_inverted_index", "publication_year", "primary_topic.id",
        "keywords.list.element.display_name", "cited_by_count"]
FOOTER = 1_500_000    # bytes read from the end of a part: holds the parquet footer
GAP = 400_000         # columns closer together than this are fetched in one request
PARTS = config.KEYWORD_MAP_DIR / "parts"
session = None


def ai_pattern(terms=None):
    """'neural network' also matches 'neural networks' and 'neural-network'."""
    parts = [r"[\s-]+".join(map(re.escape, t.split())) + "s?" for t in terms or config.LANDSCAPE_AI_TERMS]
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE)


def rebuild_abstract(index):
    """OpenAlex stores abstracts as {word: [positions]}; put the words back in order."""
    if not index:
        return ""
    index = json.loads(index) if isinstance(index, str) else dict(index)
    index = index.get("InvertedIndex", index)
    return " ".join(w for _, w in sorted((p, w) for w, places in index.items() for p in places))


def fetch(url, start, end):
    global session
    session = session or requests.Session()
    for attempt in range(7):
        try:
            r = session.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
            if r.status_code == 206 and len(r.content) == end - start:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    raise IOError(f"could not read {url} bytes {start}-{end}")


class RemoteFile(io.RawIOBase):
    """A file on S3 that parquet can seek in, serving from ranges fetched ahead of time."""

    def __init__(self, url, size):
        self.url, self.size, self.pos, self.held = url, size, 0, []
        self.load(max(0, size - FOOTER), size)

    def load(self, start, end):
        self.held.append((start, end, fetch(self.url, start, end)))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        return self.pos

    def read(self, n=-1):
        start = self.pos
        end = self.size if n is None or n < 0 else min(start + n, self.size)
        self.pos = end
        for a, b, data in self.held:
            if a <= start and end <= b:
                return data[start - a:end - a]
        return fetch(self.url, start, end)


def ranges(row_group, columns):
    spans = []
    for i in range(row_group.num_columns):
        c = row_group.column(i)
        if c.path_in_schema in columns:
            start = c.data_page_offset
            if c.has_dictionary_page and c.dictionary_page_offset:
                start = min(start, c.dictionary_page_offset)
            spans.append((start, start + c.total_compressed_size))
    merged = []
    for a, b in sorted(spans):
        if merged and a - merged[-1][1] < GAP:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return merged


def scan_part(job):
    """One snapshot part -> parts/N.jsonl. Written last, so a killed run leaves no half file."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    number, url, size = job
    out = PARTS / f"{number}.jsonl"
    if out.exists():
        return size
    first, last = config.KEYWORD_MAP_YEARS
    domains = config.LANDSCAPE_OPENALEX_DOMAINS.split("|")
    ai, lines = ai_pattern(), []
    remote = RemoteFile(url, size)
    parquet = pq.ParquetFile(remote)
    footer = remote.held[:]
    for g in range(parquet.metadata.num_row_groups):
        group = parquet.metadata.row_group(g)
        remote.held = footer[:]
        for a, b in ranges(group, CHEAP):
            remote.load(a, b)
        t = parquet.read_row_group(g, columns=CHEAP)
        domain = pc.cast(pc.struct_field(t["primary_topic"], ["domain", "id"]), pa.string())
        keep = pc.match_substring_regex(domain, rf"(^|/)({'|'.join(domains)})$")
        keep = pc.and_(keep, pc.is_in(t["type"], pa.array(config.YEARLY_COUNTS_TYPES.split("|"))))
        keep = pc.and_(keep, pc.greater_equal(t["publication_year"], first))
        keep = pc.and_(keep, pc.less_equal(t["publication_year"], last))
        rows = pc.indices_nonzero(pc.fill_null(keep, False))
        if not len(rows):
            continue
        remote.held = footer[:]
        for a, b in ranges(group, FULL):
            remote.load(a, b)
        for r in parquet.read_row_group(g, columns=FULL).take(rows).to_pylist():
            if ai.search(r["title"] or "") or ai.search(rebuild_abstract(r["abstract_inverted_index"])):
                lines.append(json.dumps({
                    "id": r["id"].rsplit("/", 1)[-1], "title": r["title"],
                    "year": r["publication_year"], "cited": r["cited_by_count"] or 0,
                    "topic": str(r["primary_topic"]["id"]).rsplit("/", 1)[-1],
                    "terms": [k["display_name"] for k in r["keywords"] or []]}, ensure_ascii=False))
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    tmp.replace(out)
    return size


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--parts", type=int, nargs="*", help="only these part numbers, to test")
    args = ap.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    manifest = requests.get(BASE + "data/parquet/manifest.json", timeout=60).json()
    files = next(e for e in manifest["entities"] if e["entity"] == "works")["files"]
    jobs = [(i, f["url"].replace("s3://openalex/", BASE), f["meta"]["content_length"])
            for i, f in enumerate(files) if args.parts is None or i in args.parts]
    jobs.sort(key=lambda j: -j[2])   # big ones first, so the end isn't one slow part
    total, done, began = sum(j[2] for j in jobs), 0, time.time()
    with Pool(args.workers) as pool:
        for n, size in enumerate(pool.imap_unordered(scan_part, jobs), 1):
            done += size
            if n % 25 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} parts, {done / 1e9:.0f} of {total / 1e9:.0f} GB, "
                      f"{(time.time() - began) / 60:.0f} min", flush=True)
    if args.parts is not None:
        return
    topics = {}
    listing = requests.get(BASE + "data/jsonl/manifest.json", timeout=60).json()
    for f in next(e for e in listing["entities"] if e["entity"] == "topics")["files"]:
        raw = requests.get(f["url"].replace("s3://openalex/", BASE), timeout=120).content
        for line in gzip.decompress(raw).decode("utf-8").splitlines():
            t = json.loads(line)
            topics[t["id"].rsplit("/", 1)[-1]] = t["field"]["display_name"]
    with open(config.KEYWORD_MAP_DIR / "papers.jsonl", "w", encoding="utf-8") as out:
        for part in sorted(PARTS.glob("*.jsonl")):
            out.write(part.read_text(encoding="utf-8"))
    (config.KEYWORD_MAP_DIR / "manifest.json").write_text(json.dumps(
        {"snapshot": manifest["date"], "topic_fields": topics}, indent=1), encoding="utf-8")
    print(f"Wrote {config.KEYWORD_MAP_DIR / 'papers.jsonl'}")


if __name__ == "__main__":
    main()
