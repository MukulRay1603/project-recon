"""RECON HTTP API.

Run locally:  uvicorn api:app --port 8000
Docs:         http://127.0.0.1:8000/docs

Endpoints
  GET  /                  the web page (web/index.html)
  GET  /health            configuration status (never returns keys)
  POST /research          run the pipeline, return the result as JSON
  POST /research/stream   same, as server-sent events, one per pipeline step

The same input rules as the UI apply (src/validation.py). Three in-memory
limits protect a free deployment:
  per client       RATE_LIMIT questions per RATE_WINDOW_S seconds
  whole server     RECON_DAILY_LIMIT questions per UTC day (default 100), so
                   one busy day cannot use up the free LLM quota
  at the same time RECON_MAX_CONCURRENT runs (default 2), so a small
                   instance does not run out of memory
Put a real gateway in front for anything larger than a demo.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from collections import defaultdict, deque

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import llm_config, verify
from src.validation import DECAY_OPTIONS, MAX_QUERY_CHARS, validate_inputs

load_dotenv()
logging.basicConfig(format="%(levelname)s: %(name)s: %(message)s")
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # other modules stay at warning, so questions are not logged

RATE_LIMIT = 5          # requests
RATE_WINDOW_S = 60.0    # per this many seconds, per client address


class RateLimiter:
    def __init__(self, limit: int = RATE_LIMIT, window: float = RATE_WINDOW_S, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            if len(self._hits) > 10_000:  # drop idle clients so memory stays bounded
                for k in [k for k, h in self._hits.items() if not h or now - h[-1] > self.window]:
                    del self._hits[k]
            hits = self._hits[key]
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


limiter = RateLimiter()


class ClientDailyLimit:
    """Questions per client address and UTC day, so one visitor cannot use up
    the whole server's daily budget. In memory, like the other limits."""

    def __init__(self, limit: int, today=lambda: datetime.now(timezone.utc).date()):
        self.limit, self.today = limit, today
        self._day, self._used = None, {}
        self._lock = threading.Lock()

    def take(self, key: str) -> bool:
        with self._lock:
            day = self.today()
            if day != self._day:
                self._day, self._used = day, {}
            if self._used.get(key, 0) >= self.limit:
                return False
            self._used[key] = self._used.get(key, 0) + 1
            return True


class DailyBudget:
    """Questions accepted per UTC day, for the whole server."""

    def __init__(self, limit: int, today=lambda: datetime.now(timezone.utc).date()):
        self.limit, self.today = limit, today
        self._day, self._used = None, 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            day = self.today()
            if day != self._day:
                self._day, self._used = day, 0
            if self._used >= self.limit:
                return False
            self._used += 1
            return True

    def remaining(self) -> int:
        with self._lock:
            if self.today() != self._day:
                return self.limit
            return max(0, self.limit - self._used)


def _env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, default)))
    except ValueError:
        return default


budget = DailyBudget(_env_int("RECON_DAILY_LIMIT", 100))
client_daily = ClientDailyLimit(_env_int("RECON_CLIENT_DAILY_LIMIT", 30))
_slots = threading.BoundedSemaphore(_env_int("RECON_MAX_CONCURRENT", 2))


class RunSlot:
    """One of the RECON_MAX_CONCURRENT run slots; 503 if all are taken.

    release() is safe to call more than once. A slot that is never released
    explicitly (for example a stream the client dropped before it started) is
    released when the object is garbage collected, so slots cannot leak."""

    def __init__(self) -> None:
        if not _slots.acquire(blocking=False):
            raise HTTPException(status_code=503, detail="The server is busy with other questions. "
                                                        "Try again in a minute.",
                                headers={"Retry-After": "60"})
        self._held = True
        self._lock = threading.Lock()

    def release(self) -> None:
        with self._lock:
            if self._held:
                self._held = False
                _slots.release()

    def __enter__(self) -> RunSlot:
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def __del__(self) -> None:
        if getattr(self, "_held", False):
            self.release()


def take_budget() -> None:
    if not budget.take():
        raise HTTPException(status_code=429, detail="The daily demo limit is reached. Try again tomorrow "
                                                    "(the limit resets at 00:00 UTC).")


def client_key(request: Request) -> str:
    """Client address. RECON_TRUST_PROXY is the number of reverse proxies in
    front of the server: each appends the address it saw to X-Forwarded-For,
    so with N proxies the client is the Nth entry from the end. Entries before
    that come from the client and could be forged to dodge the limit.
    When the host sets a header with the client address itself (for example
    True-Client-IP behind a CDN), name it in RECON_CLIENT_IP_HEADER; only do
    this when the host overwrites that header, or clients could forge it."""
    header = os.getenv("RECON_CLIENT_IP_HEADER", "").strip().lower()
    if header and request.headers.get(header):
        return request.headers[header].split(",")[0].strip()
    hops = os.getenv("RECON_TRUST_PROXY", "0").strip()
    entries = [a.strip() for a in request.headers.get("x-forwarded-for", "").split(",") if a.strip()]
    if entries and hops.isdigit() and int(hops) > 0:
        return entries[-min(int(hops), len(entries))]
    return request.client.host if request.client else "unknown"


def masked(address: str) -> str:
    """Enough of an address to tell a visitor from a proxy, not to identify anyone."""
    address = address.strip()
    if ":" in address:
        return ":".join(address.split(":")[:2]) + "::x"
    return ".".join(address.split(".")[:2]) + ".x.x"


def check_rate(request: Request) -> None:
    key = client_key(request)
    forwarded = [masked(a) for a in request.headers.get("x-forwarded-for", "").split(",") if a.strip()]
    logger.info(f"Client {masked(key)}, forwarded for {forwarded}")
    if not limiter.allow(key):
        raise HTTPException(status_code=429, detail="Too many requests. Try again in a minute.")
    if not client_daily.take(key):
        raise HTTPException(status_code=429, detail="You have reached today's question limit for this demo. "
                                                    "Try again tomorrow (it resets at 00:00 UTC).")


class ResearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUERY_CHARS * 2)
    session_id: str | None = None
    decay: str = Field(default="linear", description=f"one of {', '.join(DECAY_OPTIONS)}")


def _checked(req: ResearchRequest) -> tuple[str, str, str]:
    query, session_id, decay, error = validate_inputs(req.question, req.session_id, req.decay)
    if error or not query:
        raise HTTPException(status_code=400, detail=error or "The question is empty.")
    if not llm_config.llm_configured():
        raise HTTPException(status_code=503, detail="The language model is not configured. "
                                                    + llm_config.missing_config_hint())
    return query, session_id, decay


def paper_links(p) -> dict:
    """Where a reader can open the paper. Only links built from identifiers
    the source returned; the search link always works."""
    from urllib.parse import quote
    links = {}
    if p.doi:
        links["doi"] = f"https://doi.org/{p.doi}"
    pid = p.paper_id or ""
    if (p.source or "").removesuffix("+counter") == "semantic_scholar" and pid and "/" not in pid:
        links["semantic_scholar"] = f"https://www.semanticscholar.org/paper/{quote(pid)}"
    if pid.startswith("openalex:https://openalex.org/W"):
        links["openalex"] = pid.removeprefix("openalex:")
    if (getattr(p, "pdf_url", "") or "").startswith(("https://", "http://")):
        links["pdf"] = p.pdf_url
    links["scholar"] = "https://scholar.google.com/scholar?q=" + quote(p.title or "")
    return links


def _paper(p, scores: dict) -> dict:
    rs = scores.get(p.paper_id) or {}
    return {"title": p.title, "year": p.year, "doi": p.doi or None, "citations": p.citation_count,
            "source": (p.source or "").removesuffix("+counter"), "reliability": rs.get("score"), "label": rs.get("dominant_signal"),
            "reason": rs.get("reason"), "authors": list(p.authors or [])[:12],
            "abstract": (p.abstract or "")[:4000], "venue": getattr(p, "venue", "") or "",
            "retracted": bool(getattr(p, "is_retracted", False)), "links": paper_links(p)}


def _web(r) -> dict:
    url = r.url if (r.url or "").startswith(("https://", "http://")) else ""
    return {"title": r.title, "url": url, "snippet": r.snippet, "year": r.inferred_year, "source": r.source}


def _with_stance(papers: list[dict], stance: dict) -> list[dict]:
    for i, p in enumerate(papers):
        p["stance"] = stance.get(str(i))
    return papers


def result_json(state: dict) -> dict:
    scores = state.get("paper_reliability_scores") or {}
    return {
        "verdict": state.get("critic_verdict", ""),
        "critic_notes": state.get("critic_notes", ""),
        # Searches actually repeated; retry_count counts failed critiques.
        "retries": sum(t.get("node") == "retry_retriever" for t in state.get("trace") or []),
        "answer_failed": bool(state.get("answer_failed")),
        "off_topic": bool(state.get("off_topic")),
        "answer": state.get("synthesized_position", ""),
        "claims": [c.__dict__ for c in state.get("claim_confidences") or []],
        "papers": _with_stance([_paper(p, scores) for p in state.get("retrieved_papers") or []],
                               state.get("citation_stance") or {}),
        "counter_evidence": [_paper(p, {}) for p in state.get("opposing_papers") or []],
        "web": [_web(r) for r in (state.get("web_results") or [])[:3]],
        "citation_check": state.get("citation_check") or {},
        "support": state.get("support_check") or [],
        "support_summary": verify.summary(state.get("support_check") or []),
        "trace": state.get("trace") or [],
        "latency_ms": round(state.get("latency_ms", 0.0), 1),
        "session_id": state.get("session_id", ""),
    }


def checks_json(state: dict) -> dict:
    """What the verifier adds, sent after the answer so the page can show the
    answer without waiting for the paper-text checks."""
    return {
        "support": state.get("support_check") or [],
        "support_summary": verify.summary(state.get("support_check") or []),
        "stance": state.get("citation_stance") or {},
        "trace": state.get("trace") or [],
        "latency_ms": round(state.get("latency_ms", 0.0), 1),
    }


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


PIPELINE = ["session_loader", "planner", "retriever", "counter_evidence", "critic"]


def next_step(node: str, state: dict) -> str | None:
    """The node the graph runs after `node`, for progress display."""
    if node == "critic":
        done = state.get("critic_verdict") in ("PASS", "FORCED_PASS") or (state.get("retry_count") or 0) >= 2
        return "synthesizer" if done else "retry_retriever"
    if node == "retry_retriever":
        return "critic"
    if node == "synthesizer":
        return "verifier" if verify.enabled() else None
    if node in PIPELINE[:-1]:
        return PIPELINE[PIPELINE.index(node) + 1]
    return None


app = FastAPI(title="RECON API", version="1.0",
              description="Literature research with stale-evidence detection.")


class _Static(StaticFiles):
    """StaticFiles that always labels fonts correctly. The woff2 type is not
    in every OS mime registry, and mimetypes.init() elsewhere can reset an
    add_type() call."""

    def file_response(self, full_path, *args, **kwargs):
        response = super().file_response(full_path, *args, **kwargs)
        if str(full_path).endswith(".woff2"):
            response.headers["content-type"] = "font/woff2"
            response.headers["cache-control"] = "public, max-age=31536000, immutable"  # fonts never change
        else:
            # Revalidate the page's CSS and JS on every load (a cheap 304 when
            # unchanged), so visitors never mix old and new files after a deploy.
            response.headers["cache-control"] = "no-cache"
        return response


WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
app.mount("/static", _Static(directory=WEB_DIR), name="static")

# Only needed when the page is hosted on another origin (for example GitHub
# Pages): RECON_CORS_ORIGINS=https://user.github.io
_origins = [o.strip() for o in os.getenv("RECON_CORS_ORIGINS", "").split(",") if o.strip()]
if _origins:
    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(os.path.join(WEB_DIR, "index.html"), headers={"cache-control": "no-cache"})


_warm_lock = threading.Lock()
_warm_started = False


def _warm_up() -> None:
    """Load the embedding model and the pipeline once, in the background, so
    the first question after a cold start does not pay for it (measured
    4.4 s for the model alone). The host's health check and the page's status
    check both call /health, which starts this."""
    global _warm_started
    if os.environ.get("RECON_WARMUP", "1") == "0":
        return
    with _warm_lock:
        if _warm_started:
            return
        _warm_started = True

    def run():
        try:
            from src.embeddings import get_embedder
            import src.graph  # noqa: F401  (imports LangGraph and the agents)
            get_embedder().encode(["warm up"])
            logger.info("Warm-up done")
        except Exception:  # noqa: BLE001
            logger.exception("Warm-up failed; the first question will load the model instead")

    threading.Thread(target=run, name="warm-up", daemon=True).start()


@app.get("/health")
def health() -> dict:
    _warm_up()
    try:
        provider, model = llm_config.provider(), llm_config.model_name()
    except llm_config.LLMConfigError:
        provider, model = "invalid", ""
    return {"status": "ok", "llm_configured": llm_config.llm_configured(), "provider": provider, "model": model,
            "daily_remaining": budget.remaining()}


def _stream_fn():
    from src.graph import stream_recon
    return stream_recon


@app.post("/research")
def research(req: ResearchRequest, request: Request, stream_fn=Depends(_stream_fn)) -> dict:
    query, session_id, decay = _checked(req)
    state: dict = {}
    with RunSlot():  # a busy reply (503) costs no rate token and no budget
        check_rate(request)  # after validation, so rejected input does not use up the quota
        take_budget()
        try:
            for node, state in stream_fn(query=query, session_id=session_id, decay_config=decay):
                pass
        except Exception:
            logger.exception("Pipeline error")
            raise HTTPException(status_code=502, detail="The pipeline failed. Check the server log.")
    return result_json(state)


@app.post("/research/stream")
def research_stream(req: ResearchRequest, request: Request, stream_fn=Depends(_stream_fn)) -> StreamingResponse:
    query, session_id, decay = _checked(req)
    # Take the slot first so a busy server answers 503 before the stream starts
    # and without costing a rate token; the generator releases it when the
    # stream ends or the client leaves.
    slot = RunSlot()
    try:
        check_rate(request)
        take_budget()
    except HTTPException:
        slot.release()
        raise

    def events():
        t0 = time.time()
        sent_early = False
        try:
            for node, state in stream_fn(query=query, session_id=session_id, decay_config=decay):
                if node == "__done__":
                    # The answer went out after the synthesizer; only the checks are new.
                    yield _sse("checks", checks_json(state)) if sent_early else _sse("result", result_json(state))
                    continue
                step = (state.get("trace") or [{}])[-1]
                payload = {"node": node, "ms": step.get("ms"), "next": next_step(node, state),
                           "verdict": state.get("critic_verdict") if node == "critic" else None}
                yield _sse("step", payload)
                if node == "synthesizer" and verify.enabled():
                    early = {**result_json(state), "checks_pending": True,
                             "latency_ms": round((time.time() - t0) * 1000, 1)}
                    yield _sse("result", early)
                    sent_early = True
        except Exception:
            logger.exception("Pipeline error")
            yield "event: error\ndata: {\"detail\": \"The pipeline failed.\"}\n\n"
        finally:
            slot.release()

    return StreamingResponse(events(), media_type="text/event-stream")
