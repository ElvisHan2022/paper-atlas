"""The shape of every count's history, read from its share of its baseline year by year.

    python trend_shapes.py     # reads yearly_counts.csv, writes shapes.csv, logs shape changes

Share, not raw count, because raw counts rise with the whole literature. Rules, in order (the
knobs are in config.py and were fixed from the definitions in backtest_terms.json):
  too few        never reached GROWTH_MIN_COUNT papers in a year
  emerging       first reached it within the last SHAPE_EMERGING_YEARS full years
  s-curve        share near its peak, and at some point doubled within SHAPE_RISE_SPAN years
  steady         share near its peak without ever doubling that fast
  absorbed       share well below its peak while papers stay near their peak: the word is
                 losing ground to the field around it, not disappearing
  burst-plateau  share and papers fell, then settled over the last three years
  fad            share and papers fell and are still falling, or fell below SHAPE_FAD_FLOOR

Every run re-reads the whole history, so a term moving from s-curve to absorbed is caught the
first time the counts are refreshed after it happens; shape_history.csv keeps each change.
"""
import csv
from datetime import date

import baseline_growth
import config

OUT_FIELDS = ["level", "id", "label", "kind", "baseline", "shape", "takeoff", "peak_year",
              "share_vs_peak", "papers_vs_peak", "path"]
HISTORY_FIELDS = ["date", "level", "id", "kind", "shape", "previous"]


def shares(counts, base, last):
    return {y: counts.get(y, 0) / base[y] for y in sorted(base) if y <= last and base[y]}


def classify(counts, base, last, min_count=config.GROWTH_MIN_COUNT):
    """(shape, details) using only years up to `last`, so it can be replayed as of any year."""
    share = shares(counts, base, last)
    eligible = [y for y in share if counts.get(y, 0) >= min_count]
    if not eligible:
        return "too few", {}
    first = eligible[0]
    if first > last - config.SHAPE_EMERGING_YEARS:
        return "emerging", {"takeoff": first}
    span = {y: s for y, s in share.items() if y >= first}   # earlier years are misdated noise
    peak_year = max(span, key=span.get)
    peak_papers = max(counts.get(y, 0) for y in span)
    details = {"peak_year": peak_year, "takeoff": takeoff(span),
               "share_vs_peak": span[last] / span[peak_year],
               "papers_vs_peak": counts.get(last, 0) / peak_papers}
    if details["share_vs_peak"] >= config.SHAPE_NEAR_PEAK:
        step = min(config.SHAPE_RISE_SPAN, last - first)
        best = max((span[y + step] / span[y] for y in span if y + step <= last and span[y]),
                   default=0)
        return ("s-curve" if best >= config.SHAPE_RISE_RATIO else "steady"), details
    if details["papers_vs_peak"] >= config.SHAPE_HOLD:
        return "absorbed", details
    recent = [span[y] for y in range(last - 2, last + 1) if y in span]
    settled = min(recent) > 0 and max(recent) / min(recent) <= config.SHAPE_SETTLED
    if details["share_vs_peak"] >= config.SHAPE_FAD_FLOOR and settled:
        return "burst-plateau", details
    return "fad", details


def takeoff(span):
    """First year the share reached a quarter of its peak: roughly when it took off."""
    peak = max(span.values())
    return next(y for y, s in span.items() if s >= peak / 4)


def path(counts, base, last, start=2013):
    """How the shape read as of each year, compressed to the changes."""
    steps = []
    for as_of in range(start, last + 1):
        shape = classify(counts, base, as_of)[0]
        if not steps or steps[-1][1] != shape:
            steps.append((as_of, shape))
    return steps


def shape_rows(series, labels, groups, last):
    rows = []
    for key, counts in series.items():
        level, id_, kind = key
        base_key = baseline_growth.baseline_of(level, kind, groups.get(id_))
        if base_key is None:
            continue
        base = series[base_key]
        shape, d = classify(counts, base, last)
        rows.append({"level": level, "id": id_, "label": labels[key], "kind": kind,
                     "baseline": base_key[1], "shape": shape, "takeoff": d.get("takeoff"),
                     "peak_year": d.get("peak_year"),
                     "share_vs_peak": round(d["share_vs_peak"], 3) if "share_vs_peak" in d else None,
                     "papers_vs_peak": round(d["papers_vs_peak"], 3) if "papers_vs_peak" in d else None,
                     "path": " -> ".join(f"{y} {s}" for y, s in path(counts, base, last))})
    return rows


def log_changes(rows, history_path, today=None):
    """Append a row for every shape that differs from the last one recorded; return them."""
    last_seen = {}
    if history_path.exists():
        with open(history_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                last_seen[(r["level"], r["id"], r["kind"])] = r["shape"]
    changes = [{"date": (today or date.today()).isoformat(), "level": r["level"], "id": r["id"],
                "kind": r["kind"], "shape": r["shape"],
                "previous": last_seen.get((r["level"], r["id"], r["kind"]), "")}
               for r in rows if last_seen.get((r["level"], r["id"], r["kind"])) != r["shape"]]
    new_file = not history_path.exists()
    with open(history_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(changes)
    return changes


def last_full_year(series):
    return max(max(c) for c in series.values())


def main():
    series, labels = baseline_growth.load(config.YEARLY_COUNTS_DIR / "yearly_counts.csv")
    rows = shape_rows(series, labels, baseline_growth.term_groups(), last_full_year(series))
    out = config.YEARLY_COUNTS_DIR / "shapes.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    changes = log_changes(rows, config.YEARLY_COUNTS_DIR / "shape_history.csv")
    for c in changes:
        if c["previous"]:
            print(f"  shape changed: {c['id']} ({c['kind']}) {c['previous']} -> {c['shape']}")
    print(f"Wrote {len(rows)} shapes to {out}; {len(changes)} new or changed since the last run")


if __name__ == "__main__":
    main()
