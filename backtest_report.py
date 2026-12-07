"""Score the shape detector against the expectations frozen in backtest_terms.json.

    python backtest_report.py     # writes data/yearly_counts/backtest.md

Two questions: did it name the right shape today, and replaying the counts year by year, when
would it first have flagged each term as rising? A flag before the expected take-off is lead
time; one after it is lag. Caveat: the replay uses today's counts, which include papers indexed
late, so a real run in a past year would have seen slightly less.
"""
import json

import baseline_growth
import config
import trend_shapes

RISING = {"emerging", "s-curve"}


def score(term, counts, base, last):
    shape, d = trend_shapes.classify(counts, base, last)
    steps = trend_shapes.path(counts, base, last)
    flagged = next((y for y, s in steps if s in RISING), None)
    rise = term.get("rise")
    detected = d.get("takeoff")
    return {"id": term["id"], "group": term["group"], "expect": term["expect"], "shape": shape,
            "shape_ok": shape == term["expect"], "rise": rise, "takeoff": detected,
            "rise_ok": None if rise is None or detected is None
            else abs(detected - rise) <= config.BACKTEST_RISE_TOLERANCE,
            "flagged": flagged, "lead": None if rise is None or flagged is None else rise - flagged,
            "path": " -> ".join(f"{y} {s}" for y, s in steps)}


def results(series, terms, last):
    out = []
    for t in terms:
        base_key = baseline_growth.baseline_of("term", "all", t["group"])
        out.append(score(t, series[("term", t["id"], "all")], series[base_key], last))
    return out


def markdown(rows, last):
    shapes = sum(r["shape_ok"] for r in rows)
    rises = [r for r in rows if r["rise_ok"] is not None]
    lines = [f"# Backtest: shape detector vs frozen expectations (counts to {last})", "",
             f"- Shape right today: **{shapes} of {len(rows)}**",
             f"- Take-off within {config.BACKTEST_RISE_TOLERANCE} year of the expected one: "
             f"**{sum(r['rise_ok'] for r in rises)} of {len(rises)}**", "",
             "Misses stay as misses: the expectations and the rules were both fixed before this "
             "report was first run.", "",
             "| Term | Group | Expected | Detected | | Expected rise | Take-off | First flagged "
             "rising | How it read over time |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['group']} | {r['expect']} | {r['shape']} | "
                     f"{'yes' if r['shape_ok'] else 'no'} | {r['rise'] or ''} | "
                     f"{r['takeoff'] or ''} | {r['flagged'] or ''} | {r['path']} |")
    return "\n".join(lines) + "\n"


def main():
    series, _ = baseline_growth.load(config.YEARLY_COUNTS_DIR / "yearly_counts.csv")
    terms = json.loads(config.BACKTEST_TERMS.read_text(encoding="utf-8"))["terms"]
    last = trend_shapes.last_full_year(series)
    rows = results(series, terms, last)
    out = config.YEARLY_COUNTS_DIR / "backtest.md"
    out.write_text(markdown(rows, last), encoding="utf-8")
    print(markdown(rows, last))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
