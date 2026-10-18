"""The search UI: a tiny local web server around pipeline.py. Standard library only.

    python app.py            # then open http://127.0.0.1:8000

The browser posts a query, gets a job id back, and polls /api/jobs/<id> about three times
a second for progress. The pipeline runs in a background thread, so the page stays live.
"""
import argparse
import json
import subprocess
import sys
import threading
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import config
import export
import landscape
import landscape_report
import llm
import pipeline
import sources

PAGE = config.ROOT / "templates" / "app.html"
jobs = {}                 # job id -> dict the browser polls
jobs_lock = threading.Lock()


def running_job():
    with jobs_lock:
        return next((j for j in jobs.values() if j["status"] == "running"), None)


def new_job(query, source_names=None, lens="balanced"):
    """Start a search, or return the one already running.

    One search at a time: they share the local models and the database, and parallel
    searches mostly just slow each other down.
    """
    busy = running_job()
    if busy:
        return busy["id"], busy["query"]
    job_id = uuid.uuid4().hex[:12]
    job = {"id": job_id, "query": query, "sources": source_names, "lens": lens,
           "status": "running", "stage": 0, "percent": 0.0, "message": "Starting",
           "error": None, "result": None}
    with jobs_lock:
        jobs[job_id] = job
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return job_id, None


def run_job(job):
    def report(stage, fraction, message):
        with jobs_lock:
            job["stage"] = stage
            job["percent"] = round(pipeline.overall_percent(stage, fraction), 1)
            job["message"] = message

    try:
        result = pipeline.run(job["query"], report, job["sources"], job["lens"])
        with jobs_lock:
            job.update(status="done", percent=100.0, stage=len(pipeline.STAGES),
                       message="Done", result=result)
    except pipeline.PipelineError as e:
        with jobs_lock:
            job.update(status="error", error=str(e))
    except Exception as e:  # unexpected: log it, and still tell the browser
        traceback.print_exc()
        with jobs_lock:
            job.update(status="error", error=f"Something went wrong: {e}")


def method_facts():
    """The numbers behind every step, read from config.py and the live landscape, so the
    "How it works" page can never drift from what the code does."""
    return {
        "sources": config.SOURCES,
        "source_limits": config.SOURCE_LIMITS,
        "trials_limit": config.TRIALS_LIMIT,
        "shortlist": config.WEB_LLM_SHORTLIST,
        "top_n": config.WEB_TOP_N,
        "workers": config.WEB_WORKERS,
        "lens_weight": config.LENS_WEIGHT,
        "lenses": {k: {"label": v["label"], "criteria": v["criteria"]} for k, v in config.LENSES.items()},
        "models": {"minilm": config.CROSS_ENCODERS["minilm"], "bge": config.CROSS_ENCODERS["bge"],
                   "llm": config.LLM_MODEL, "review": config.REVIEW_MODEL,
                   "verify": config.VERIFY_MODEL, "embed": config.EMBED_MODEL},
        "prices": [config.PRICE_INPUT_PER_M, config.PRICE_OUTPUT_PER_M],
        "pdf_max_chars": config.PDF_MAX_CHARS,
        "cluster_k": config.CLUSTER_K_RANGE,
        "rubric": [{"level": lv, "label": label, "description": desc}
                   for lv, label, desc in pipeline.RUBRIC],
        "review_sections": [label for _, label in pipeline.REVIEW_SECTIONS],
        "n_opportunities": config.N_OPPORTUNITIES,
        "landscape_knobs": {
            "alpha": config.LANDSCAPE_ALPHA, "match_threshold": config.LANDSCAPE_MATCH_THRESHOLD,
            "max_fields": config.LANDSCAPE_MAX_FIELDS,
            "default_fit": config.LANDSCAPE_DEFAULT_FIT, "min_extracted": config.LANDSCAPE_MIN_EXTRACTED,
            "open_data_min": config.LANDSCAPE_OPEN_DATA_MIN, "ai_terms": config.LANDSCAPE_AI_TERMS,
            "top_journals": list(config.TOP_JOURNALS)},
        "landscape": landscape.summary(),
    }


def saved_run(name):
    """A saved search by file name, or None. Only plain names inside RUNS_DIR; no "../" tricks."""
    name = unquote(name)
    path = config.RUNS_DIR / name
    if "/" in name or "\\" in name or not name.endswith(".json") or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def recent_runs(limit=6):
    if not config.RUNS_DIR.exists():
        return []
    out = []
    for path in sorted(config.RUNS_DIR.glob("*.json"), reverse=True)[:limit]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            out.append({"file": path.name, "query": data["query"],
                        "created_at": data["created_at"]})
        except (OSError, ValueError, KeyError):
            continue
    return out


class Handler(BaseHTTPRequestHandler):
    def send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, text, kind, download=None):
        body = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/api/jobs/"):
            with jobs_lock:
                job = jobs.get(self.path.rsplit("/", 1)[-1])
                snapshot = dict(job) if job else None
            if snapshot is None:
                self.send_json({"error": "unknown job"}, 404)
            else:
                snapshot["stages"] = pipeline.STAGES
                self.send_json(snapshot)
        elif self.path == "/api/options":
            self.send_json({
                "sources": config.SOURCES,
                "unavailable": {s: why for s in config.SOURCES if (why := sources.unavailable(s))},
                "lenses": {k: {"label": v["label"], "summary": v["summary"]}
                           for k, v in config.LENSES.items()},
                "has_llm": llm.has_key(),
                "key_status": llm.KEY_STATUS,
                "key_hint": llm.masked_key(),
                "key_problem": llm.key_problem(),
                "env_path": str(config.ROOT / ".env"),
                "version": VERSION,
            })
        elif self.path == "/api/method":
            try:
                self.send_json(method_facts())
            except Exception as e:   # a damaged landscape file shouldn't hide the whole page
                traceback.print_exc()
                self.send_json({"error": f"Could not read the landscape: {e}"}, 500)
        elif self.path == "/landscape":
            doc = landscape.current_doc()
            body = landscape_report.PAGE.format(svg=landscape_report.scatter(doc)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/runs":
            self.send_json(recent_runs())
        elif self.path.startswith("/api/runs/"):
            run = saved_run(self.path.rsplit("/", 1)[-1])
            if run is None:
                self.send_json({"error": "not found"}, 404)
            else:
                self.send_json(run)
        elif self.path.startswith(("/export/", "/report/")):
            # /export/<run>.json -> Markdown for another model; /report/<run>.json -> shareable page.
            path, _, query = self.path.partition("?")
            name = path.rsplit("/", 1)[-1]
            run = saved_run(name)
            if run is None:
                self.send_json({"error": "not found"}, 404)
            elif path.startswith("/export/"):
                self.send_text(export.to_markdown(run), "text/markdown",
                               download=name.replace(".json", ".md") if "download" in query else None)
            else:
                self.send_text(export.to_html(run), "text/html",
                               download=name.replace(".json", ".html") if "download" in query else None)
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/api/search":
            self.send_json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            body = {}
        query = str(body.get("query", ""))
        if len(query.strip()) < 3:
            self.send_json({"error": "Type a topic or a few keywords."}, 400)
            return
        chosen = [s for s in body.get("sources") or [] if s in config.SOURCES] or None
        lens = body.get("lens") if body.get("lens") in config.LENSES else "balanced"
        job_id, already = new_job(query[:300], chosen, lens)
        self.send_json({"job_id": job_id, "already_running": already})

    def log_message(self, fmt, *args):
        pass  # polling would flood the terminal


def report_key():
    """Check the API key once at startup and say plainly what's wrong, if anything."""
    env = config.ROOT / ".env"
    if env.exists():
        print(f".env file: {env}")
    else:
        wrong = [f.name for f in config.ROOT.glob(".env*") if f.name != ".env.example"]
        print(f".env file: NOT FOUND. Expected it at {env}"
              + (f" (found {', '.join(wrong)} instead; rename it to .env)" if wrong else ""))
    status = llm.check_key()
    messages = {
        "ok": f"Anthropic API key: OK ({llm.masked_key()})",
        "missing": (f"Anthropic API key: not found. Add a line ANTHROPIC_API_KEY=<your key> to {env}. "
                    "Searches will use the local models only."),
        "rejected": (f"Anthropic API key: REJECTED ({llm.masked_key()}). "
                     + (llm.key_problem() or "Make a new key at console.anthropic.com.")
                     + f" Paste it into {env} and restart. Until then, searches use the local "
                     "models only."),
        "unreachable": "Anthropic API key: couldn't check it (no connection?). Will try anyway.",
    }
    print(messages[status])


class Server(ThreadingHTTPServer):
    # HTTPServer turns on address reuse. On Windows that lets a second copy of the app bind
    # the same port while the first is still running, and the browser may keep talking to
    # the old copy. Turning it off makes a second copy fail loudly instead.
    allow_reuse_address = sys.platform != "win32"


def app_version():
    """Short git commit of the running code, shown on the page so stale copies are obvious."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


VERSION = app_version()


def main(host, port, open_browser):
    try:
        server = Server((host, port), Handler)
    except OSError:
        print(f"Port {port} is already in use, probably by another paper-atlas window that is "
              "still running. Close that window (or press Ctrl+C in it) and try again, or run "
              f"python app.py --port {port + 1}")
        sys.exit(1)
    url = f"http://{host}:{port}"
    print(f"paper-atlas {VERSION} is running at {url}  (Ctrl+C to stop)")
    threading.Thread(target=report_key, daemon=True).start()
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default=config.WEB_HOST)
    ap.add_argument("--port", type=int, default=config.WEB_PORT)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    main(args.host, args.port, not args.no_browser)
