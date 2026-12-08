"""Growth of every yearly count measured against the level above it (its baseline).

    python baseline_growth.py     # reads yearly_counts.csv, writes growth.csv beside it

More papers are published every year, so raw growth mostly measures the tide. Excess growth
divides a count's growth by its baseline's growth over the same years: 1.0 means it only
kept pace, 2.0 means it grew twice as fast as the level it belongs to, 0.5 half as fast.

Baselines: medicine is the tide; AI in medicine, every field, topic and non-AI term are
measured against medicine; AI papers in a field or topic and AI-method terms against AI in
medicine.
"""
import csv
import json

import config

OUT_FIELDS = ["level", "id", "label", "kind", "baseline", "start", "end", "n_start", "n_end",
              "growth", "baseline_growth", "excess", "share_end", "note"]


def load(path):
    """{(level, id, kind): {year: count}} plus labels, full years only."""
    series, labels = {}, {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["partial_year"] == "True":
                continue
            key = (r["level"], r["id"], r["kind"])
            series.setdefault(key, {})[int(r["year"])] = int(r["count"])
            labels[key] = r["label"]
    return series, labels


def term_groups():
    terms = json.loads(config.BACKTEST_TERMS.read_text(encoding="utf-8"))["terms"]
    return {t["id"]: t["group"] for t in terms}


def baseline_of(level, kind, group=None):
    """The level a count is compared with, or None for medicine itself."""
    if level == "medicine":
        return None
    if (level in ("field", "topic", "check") and kind == "ai") or (level == "term" and group == "AI methods"):
        return ("ai_medicine", "ai_medicine", "all")
    return ("medicine", "medicine", "all")


def compare(counts, base, start, end, min_count=config.GROWTH_MIN_COUNT):
    """Growth, baseline growth and their ratio over one window; None where it means nothing."""
    n0, n1 = counts.get(start, 0), counts.get(end, 0)
    b0, b1 = base.get(start, 0), base.get(end, 0)
    row = {"start": start, "end": end, "n_start": n0, "n_end": n1, "growth": None,
           "baseline_growth": round(b1 / b0, 3) if b0 else None, "excess": None,
           "share_end": round(n1 / b1, 6) if b1 else None, "note": ""}
    if n0 < min_count:
        row["note"] = "new" if n1 >= min_count else "too few"
        return row
    row["growth"] = round(n1 / n0, 3)
    if row["baseline_growth"]:
        row["excess"] = round(row["growth"] / row["baseline_growth"], 3)
    return row


def growth_rows(series, labels, groups, windows=config.GROWTH_WINDOWS):
    rows = []
    for key, counts in series.items():
        level, id_, kind = key
        base_key = baseline_of(level, kind, groups.get(id_))
        if base_key is None:
            continue
        for start, end in windows:
            rows.append({"level": level, "id": id_, "label": labels[key], "kind": kind,
                         "baseline": base_key[1], **compare(counts, series[base_key], start, end)})
    return rows


def main():
    series, labels = load(config.YEARLY_COUNTS_DIR / "yearly_counts.csv")
    rows = growth_rows(series, labels, term_groups())
    out = config.YEARLY_COUNTS_DIR / "growth.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    last = config.GROWTH_WINDOWS[-1]
    ranked = sorted((r for r in rows if r["end"] == last[1] and r["excess"] is not None),
                    key=lambda r: -r["excess"])
    print(f"Excess growth {last[0]}-{last[1]} (1.0 = kept pace with its baseline):")
    for r in ranked:
        print(f"  {r['excess']:>6.2f}  x{r['growth']:<6} vs x{r['baseline_growth']:<6} "
              f"{r['level']:11} {r['id']:24} {r['kind']}")
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
