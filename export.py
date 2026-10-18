"""Export a finished search as Markdown (to paste into another model for checking) or as a
self-contained report page (to share, or to save as PDF from the browser's print dialog).

    python export.py outputs/runs/<run>.json            # writes outputs/exports/<run>.md and .html

Both leave out anything personal: the private fit, the entry score built from it, and the
owner's priors never appear, so an export is safe to send to someone else.
"""
import argparse
import html
import json
import re
from pathlib import Path

import config

VALIDATION_BRIEF = """\
> **For the model reviewing this export.** paper-atlas searched the literature for the topic below,
> ranked the papers, extracted structured facts, wrote a review and proposed opportunities to
> contribute. A separate checker already audited the cited claims against the abstracts; its verdicts
> are included. Please:
> 1. Check every claim that cites a paper as [n] against that paper's abstract and evidence quotes
>    under **Papers**. Mark each supported, partly supported or unsupported, and say why.
> 2. Judge whether each opportunity is really open. Name any well-known work that already fills it.
> 3. Name important papers, datasets or groups this search missed.
> 4. Say whether each starter project is feasible for a master's student in the stated weeks.
> Keep your verdicts separate from the export's own claims.
"""


def landscape_lines(f):
    """The field's public numbers. Fit and entry score are personal, so they are left out."""
    if not f:
        return []
    m, q = f.get("metrics") or {}, f.get("quality") or {}
    lines = [f"- **Field:** {f.get('label')}" + (f" ({f['quadrant']})" if f.get("quadrant") else " (provisional, not ranked)")]
    also = [a.get("label") for a in f.get("also") or []]
    if also:
        lines.append(f"- **Also in:** {', '.join(also)}")
    if f.get("quadrant"):
        lines.append(f"- **Momentum** {num(m.get('momentum'))} · **crowding** {num(m.get('crowding'))} · "
                     f"**ML whitespace** {num(m.get('whitespace'))} (percentiles among mapped fields, 0-100)")
    if q.get("warrant_gap") is not None:
        lines.append(f"- **Not externally validated:** {round(q['warrant_gap'] * 100)}% of extracted papers "
                     f"(running average over {q.get('observations', 1)} searches)")
    return lines


def num(x):
    return "–" if x is None else f"{x:.0f}"


def paper_ref(p):
    authors = p.get("authors") or []
    who = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
    link = f"https://doi.org/{p['doi']}" if p.get("doi") else p.get("url") or ""
    return f"{who} ({p.get('year') or 'n.d.'}). {p['title']}. *{p.get('venue') or 'venue unknown'}*." + (f" {link}" if link else "")


def check_lines(check):
    out = []
    for c in (check or {}).get("claims") or []:
        cites = ", ".join(str(n) for n in c.get("cites") or [])
        out.append(f"  - *{c['verdict']}* [{cites}]: {c['claim']} ({c.get('reason', '')})")
    return out


def to_markdown(run):
    """Everything a reviewing model needs: claims, their citations, and the papers' own text."""
    o, rv = run.get("opportunities"), run.get("review")
    md = [f"# {run.get('topic') or run['query']}", "",
          f"Search: \"{run['query']}\" · {run.get('created_at', '')[:10]} · {run.get('n_candidates')} candidate papers · "
          f"lens: {(run.get('lens') or {}).get('label', 'Balanced')}", "",
          f"**Relevance criteria:** {run.get('criteria', '')}", "", VALIDATION_BRIEF]
    if run.get("landscape"):
        md += ["## Where this topic sits in the research landscape", "", *landscape_lines(run["landscape"]), ""]
    if o:
        md += ["## Opportunities to contribute", "", f"**{o.get('headline') or ''}**", "", o.get("bottom_line", ""), ""]
        for i, g in enumerate(o["gaps"], 1):
            mvp = g["mvp"]
            md += [f"### {i}. {g['title']}", "", g.get("pitch") or "", "",
                   f"- **Why it's open:** {g['why_open']}",
                   f"- **Why it still holds:** {g['defense']}",
                   f"- **Evidence strength:** {g.get('evidence_strength') or 'not stated'}",
                   *[f"- **Angle — {a['angle']}:** {a['how']}" for a in g.get("angles") or []],
                   f"- **Starter project:** {mvp['title']}. {mvp['question']}",
                   f"  - Data: {mvp['data']}", f"  - Method: {mvp['method']}",
                   f"  - Validation: {mvp['validation']}", f"  - Why it signals quality: {mvp['signal']}",
                   f"  - Effort: {mvp.get('effort_weeks') or '?'} weeks, difficulty {mvp.get('difficulty') or '?'}"]
            checks = check_lines(g.get("check"))
            if checks:
                md += ["- **Independent check of the cited claims:**", *checks]
            md.append("")
    if rv:
        md += ["## Review of the top papers", "", rv.get("overview", ""), ""]
        for s in rv["sections"]:
            md += [f"### {s['title']}", "", s["summary"], "", *[f"- {k}" for k in s.get("key_points") or []]]
            checks = check_lines(s.get("check"))
            if checks:
                md += ["", "Independent check:", *checks]
            md.append("")
    clusters = (run.get("clusters") or {}).get("series") or []
    if clusters:
        md += ["## Topic clusters among all candidates", "", "| Topic | Papers | Recent share |", "|---|---|---|"]
        md += [f"| {s['name']} | {s['size']} | {round((s.get('recent_share') or 0) * 100)}% |" for s in clusters]
        md.append("")
    md += ["## Papers", "", "Numbers match the [n] citations above.", ""]
    for p in run.get("papers") or []:
        md += [f"### [{p['rank']}] {p['title']}", "", paper_ref(p), ""]
        e = p.get("extraction") or {}
        if e:
            d, r = e.get("study_design") or {}, e.get("results") or {}
            md += [f"- Design: {d.get('type')}; data: {d.get('data_source')}; n: {d.get('sample_size')}; "
                   f"validation: {d.get('validation')}",
                   f"- Headline result: {r.get('headline')}",
                   f"- Limitations stated by the authors: {'; '.join(e.get('limitations_stated') or []) or 'none found'}",
                   *[f"- Evidence quote ({k}): {v}" for k, v in (e.get("evidence") or {}).items() if v and v != "not found"]]
        md += ["", f"Abstract: {p.get('abstract') or 'not available'}", ""]
    trials = run.get("trials") or []
    if trials:
        md += ["## Registered trials", ""]
        md += [f"- {t['title']} ({t.get('nct_id')}, {t.get('status')}{', results posted' if t.get('has_results') else ''})"
               for t in trials]
        md.append("")
    md += ["## How this was made", "",
           f"Sources searched: {', '.join((run.get('sources') or {}).get('searched') or [])}. "
           f"Ranking: two local cross-encoders, then an LLM judge ({(run.get('models') or {}).get('llm', '')}) on the top "
           f"{run.get('n_shortlisted')}. The review and opportunities were written from structured extractions and "
           "audited by a separate checker that sees only abstracts and evidence quotes. Generated by paper-atlas."]
    return "\n".join(md).rstrip() + "\n"


# ---------------- shareable report ----------------

def linkify(text, ranks):
    """[3] or [2, 7] becomes links to the papers list."""
    def repl(m):
        nums = [n.strip() for n in m.group(1).split(",")]
        return "[" + ", ".join(f'<a href="#p{n}">{n}</a>' if n in ranks else n for n in nums) + "]"
    return re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", repl, html.escape(text or ""))


REPORT_CSS = """
:root { --ink: #13343b; --muted: #5e6466; --faint: #8b9092; --line: #e5e2db; --accent: #1d7d89; --soft: #e3f1f2; --bg: #fff; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --ink: #ecebe7; --muted: #a9adab; --faint: #7d8280; --line: #323535; --accent: #3fb8c5; --soft: #1d3436; --bg: #171818; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { width: min(820px, 100%); margin: 0 auto; padding: 40px 16px 64px; }
a { color: var(--accent); }
.bar { display: flex; gap: 10px; justify-content: flex-end; margin-bottom: 18px; }
.bar button { border: 1px solid var(--line); background: var(--bg); color: var(--ink); border-radius: 10px; padding: 9px 14px; font: inherit; cursor: pointer; min-height: 44px; }
.kicker { color: var(--accent); font-size: 12.5px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; margin: 0 0 10px; }
h1 { font-size: clamp(30px, 5vw, 42px); line-height: 1.12; letter-spacing: -.03em; margin: 0 0 14px; }
.lede { font-size: 18px; color: var(--muted); margin: 0 0 8px; }
.meta { color: var(--faint); font-size: 13.5px; margin: 0 0 30px; }
.kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 0 0 6px; }
.kpi { border-top: 3px solid var(--accent); padding-top: 10px; }
.kpi b { display: block; font-size: 26px; line-height: 1.15; }
.kpi span { color: var(--muted); font-size: 12.5px; }
h2 { font-size: 22px; letter-spacing: -.01em; margin: 44px 0 10px; padding-top: 18px; border-top: 1px solid var(--line); }
.opp { margin: 26px 0 0; }
.opp h3, .opp .pitch { break-after: avoid; }
.opp h3 { font-size: 21px; margin: 0 0 4px; }
.opp h3 span { color: var(--accent); margin-right: 8px; }
.pitch { color: var(--muted); font-size: 17px; margin: 0 0 10px; }
.facts { color: var(--muted); font-size: 14px; margin: 0 0 10px; }
.starter { background: var(--soft); border-radius: 12px; padding: 14px 16px; margin: 10px 0; break-inside: avoid;
  -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.starter b { display: block; }
dl { display: grid; grid-template-columns: 130px 1fr; gap: 4px 12px; margin: 8px 0 0; font-size: 14.5px; }
dt { color: var(--muted); font-weight: 600; } dd { margin: 0; }
h4 { font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: var(--faint); margin: 14px 0 2px; }
p { margin: 0 0 8px; }
ol.refs { padding-left: 0; list-style: none; font-size: 14.5px; }
ol.refs li { margin: 0 0 10px; break-inside: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 14.5px; }
th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--line); }
.foot { color: var(--faint); font-size: 13px; margin-top: 40px; }
@media (max-width: 640px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } dl { grid-template-columns: 1fr; } }
@media print { .bar { display: none; } body { font-size: 11pt; } main { padding: 0; } h2 { break-after: avoid; }
  a { color: inherit; text-decoration: none; } }
"""


def to_html(run):
    """One self-contained page: opens in any browser, prints cleanly to PDF, can be emailed."""
    e = html.escape
    o, rv, f = run.get("opportunities"), run.get("review"), run.get("landscape")
    ranks = {str(p["rank"]) for p in run.get("papers") or []}
    title = run.get("topic") or run["query"]
    parts = [f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
             f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
             f"<title>{e(title)}</title><style>{REPORT_CSS}</style></head><body><main>",
             '<div class="bar"><button onclick="window.print()">Save as PDF</button></div>',
             '<p class="kicker">Research brief · paper-atlas</p>',
             f"<h1>{e((o or {}).get('headline') or title)}</h1>"]
    if o:
        parts.append(f'<p class="lede">{linkify(o.get("bottom_line"), ranks)}</p>')
    parts.append(f'<p class="meta">{e(title)} · search “{e(run["query"])}” · {e(run.get("created_at", "")[:10])} · '
                 f'{run.get("n_candidates")} candidate papers</p>')
    if f and f.get("quadrant"):
        m, q = f.get("metrics") or {}, f.get("quality") or {}
        tiles = [(e(f["quadrant"]), "Regime"), (num(m.get("momentum")), "Momentum, of 100"),
                 (num(m.get("crowding")), "Crowding, of 100"),
                 ("–" if q.get("warrant_gap") is None else f"{round(q['warrant_gap'] * 100)}%", "Not externally validated")]
        parts.append('<div class="kpis">' + "".join(f'<div class="kpi"><b>{v}</b><span>{l}</span></div>' for v, l in tiles)
                     + "</div>")
        also = ", ".join(a.get("label") for a in f.get("also") or [])
        parts.append(f'<p class="meta">Field: {e(f.get("label"))}{" · also in " + e(also) if also else ""}. '
                     "Percentiles compare this field with the other mapped healthcare AI fields.</p>")
    if o:
        parts.append("<h2>Opportunities to contribute</h2>")
        for i, g in enumerate(o["gaps"], 1):
            mvp = g["mvp"]
            claims = (g.get("check") or {}).get("claims") or []
            ok = sum(1 for c in claims if c["verdict"] == "supported")
            facts = [x for x in [f"~{mvp['effort_weeks']} weeks" if mvp.get("effort_weeks") else "",
                                 f"{mvp['difficulty']} difficulty" if mvp.get("difficulty") else "",
                                 f"{g['evidence_strength']} evidence" if g.get("evidence_strength") else "",
                                 f"{ok} of {len(claims)} cited claims confirmed" if claims else ""] if x]
            parts.append(f'<section class="opp"><h3><span>{i:02d}</span>{e(g["title"])}</h3>'
                         f'<p class="pitch">{e(g.get("pitch") or "")}</p><p class="facts">{e(" · ".join(facts))}</p>'
                         f"<h4>Why it's open</h4><p>{linkify(g['why_open'], ranks)}</p>"
                         f"<h4>Why it still holds</h4><p>{linkify(g['defense'], ranks)}</p>"
                         + ("<h4>Angles</h4><ul>" + "".join(f"<li><b>{e(a['angle'])}.</b> {e(a['how'])}</li>"
                                                          for a in g.get("angles") or []) + "</ul>" if g.get("angles") else "")
                         + f'<div class="starter"><b>Starter project: {e(mvp["title"])}</b>{e(mvp["question"])}<dl>'
                         f"<dt>Data</dt><dd>{e(mvp['data'])}</dd><dt>Method</dt><dd>{e(mvp['method'])}</dd>"
                         f"<dt>Validation</dt><dd>{e(mvp['validation'])}</dd><dt>Why it signals quality</dt>"
                         f"<dd>{e(mvp['signal'])}</dd></dl></div></section>")
    if rv:
        parts.append(f"<h2>What the top papers show</h2><p>{linkify(rv.get('overview'), ranks)}</p>")
        for s in rv["sections"]:
            parts.append(f"<h4>{e(s['title'])}</h4><p>{linkify(s['summary'], ranks)}</p>")
        v = rv.get("verification") or {}
        if v.get("total"):
            parts.append(f'<p class="meta">A separate checker confirmed {v["supported"]} of {v["total"]} cited claims '
                         "against the papers' abstracts and quotes.</p>")
    clusters = (run.get("clusters") or {}).get("series") or []
    if clusters:
        parts.append("<h2>Topics in the literature</h2><table><tr><th>Topic</th><th>Papers</th><th>From the last two years</th></tr>"
                     + "".join(f"<tr><td>{e(s['name'])}</td><td>{s['size']}</td><td>{round((s.get('recent_share') or 0) * 100)}%</td></tr>"
                               for s in clusters) + "</table>")
    parts.append('<h2>Papers</h2><ol class="refs">')
    for p in run.get("papers") or []:
        link = f"https://doi.org/{p['doi']}" if p.get("doi") else p.get("url")
        authors = p.get("authors") or []
        who = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        parts.append(f'<li id="p{p["rank"]}"><b>[{p["rank"]}]</b> {e(who)} ({e(str(p.get("year") or "n.d."))}). '
                     + (f'<a href="{e(link)}">{e(p["title"])}</a>' if link else e(p["title"]))
                     + f". <i>{e(p.get('venue') or '')}</i></li>")
    parts.append("</ol>")
    parts.append('<p class="foot">Generated by paper-atlas from PubMed, OpenAlex, Semantic Scholar, arXiv and other '
                 "indexes. Papers were ranked by local models and an LLM judge; the summaries and opportunities were "
                 "written by an LLM and audited by a separate checker. Treat them as hypotheses to test, and check "
                 "claims against the papers before citing them.</p></main></body></html>")
    return "".join(parts)


def main(path):
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    out = config.OUTPUT_DIR / "exports"
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(path).stem
    (out / f"{stem}.md").write_text(to_markdown(run), encoding="utf-8")
    (out / f"{stem}.html").write_text(to_html(run), encoding="utf-8")
    print(f"Wrote {out / (stem + '.md')} and {out / (stem + '.html')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="a saved search, e.g. outputs/runs/<run>.json")
    main(ap.parse_args().run)
