"""RECON HTTP API.

Run locally:  uvicorn api:app --port 8000
Docs:         http://127.0.0.1:8000/docs

Endpoints
  GET  /                  the web page (web/index.html)
  GET  /health            configuration status (never returns keys)
  POST /research          run the pipeline, return the result as JSON
  POST /research/stream   same, as server-sent events, one per pipeline step

The same input rules as the UI apply (src/validation.py). A small in-memory
rate limit per client address protects the free LLM quota; put a real
gateway in front for anything larger than a demo.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import llm_config
from src.validation import DECAY_OPTIONS, MAX_QUERY_CHARS, validate_inputs

load_dotenv()
logger = logging.getLogger(__name__)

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


def client_key(request: Request) -> str:
    """Client address. Behind one reverse proxy set RECON_TRUST_PROXY=1: the
    last X-Forwarded-For entry is the address the proxy itself saw. Earlier
    entries come from the client and could be forged to dodge the limit."""
    if os.getenv("RECON_TRUST_PROXY") == "1":
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
        if forwarded:
            return forwarded
    return request.client.host if request.client else "unknown"


def check_rate(request: Request) -> None:
    if not limiter.allow(client_key(request)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again in a minute.")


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


def _paper(p, scores: dict) -> dict:
    rs = scores.get(p.paper_id) or {}
    return {"title": p.title, "year": p.year, "doi": p.doi or None, "citations": p.citation_count,
            "source": p.source, "reliability": rs.get("score"), "label": rs.get("dominant_signal"),
            "reason": rs.get("reason")}


def result_json(state: dict) -> dict:
    scores = state.get("paper_reliability_scores") or {}
    return {
        "verdict": state.get("critic_verdict", ""),
        "critic_notes": state.get("critic_notes", ""),
        "retries": state.get("retry_count", 0),
        "answer": state.get("synthesized_position", ""),
        "claims": [c.__dict__ for c in state.get("claim_confidences") or []],
        "papers": [_paper(p, scores) for p in state.get("retrieved_papers") or []],
        "counter_evidence": [_paper(p, {}) for p in state.get("opposing_papers") or []],
        "citation_check": state.get("citation_check") or {},
        "trace": state.get("trace") or [],
        "latency_ms": round(state.get("latency_ms", 0.0), 1),
        "session_id": state.get("session_id", ""),
    }


PIPELINE = ["session_loader", "planner", "retriever", "counter_evidence", "critic"]


def next_step(node: str, state: dict) -> str | None:
    """The node the graph runs after `node`, for progress display."""
    if node == "critic":
        done = state.get("critic_verdict") in ("PASS", "FORCED_PASS") or (state.get("retry_count") or 0) >= 2
        return "synthesizer" if done else "retry_retriever"
    if node == "retry_retriever":
        return "critic"
    if node in PIPELINE[:-1]:
        return PIPELINE[PIPELINE.index(node) + 1]
    return None


app = FastAPI(title="RECON API", version="1.0",
              description="Literature research with stale-evidence detection.")


WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

# Only needed when the page is hosted on another origin (for example GitHub
# Pages): RECON_CORS_ORIGINS=https://user.github.io
_origins = [o.strip() for o in os.getenv("RECON_CORS_ORIGINS", "").split(",") if o.strip()]
if _origins:
    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


@app.get("/health")
def health() -> dict:
    try:
        provider, model = llm_config.provider(), llm_config.model_name()
    except llm_config.LLMConfigError:
        provider, model = "invalid", ""
    return {"status": "ok", "llm_configured": llm_config.llm_configured(), "provider": provider, "model": model}


def _stream_fn():
    from src.graph import stream_recon
    return stream_recon


@app.post("/research")
def research(req: ResearchRequest, request: Request, stream_fn=Depends(_stream_fn)) -> dict:
    query, session_id, decay = _checked(req)
    check_rate(request)  # after validation, so rejected input does not use up the quota
    state: dict = {}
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
    check_rate(request)

    def events():
        try:
            for node, state in stream_fn(query=query, session_id=session_id, decay_config=decay):
                if node == "__done__":
                    yield f"event: result\ndata: {json.dumps(result_json(state), default=str)}\n\n"
                else:
                    step = (state.get("trace") or [{}])[-1]
                    payload = {"node": node, "ms": step.get("ms"), "next": next_step(node, state),
                               "verdict": state.get("critic_verdict") if node == "critic" else None}
                    yield f"event: step\ndata: {json.dumps(payload)}\n\n"
        except Exception:
            logger.exception("Pipeline error")
            yield "event: error\ndata: {\"detail\": \"The pipeline failed.\"}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
