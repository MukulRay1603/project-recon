"""Per-step tracing for the pipeline.

Each graph node is wrapped by `traced(name, fn)`. The wrapper times the node
and appends one entry to `state["trace"]`:

    {"node": "critic", "ms": 1234.5, "llm_calls": 3, "input_tokens": 2100,
     "output_tokens": 180}

Token counts come from a LangChain callback attached to every chat model
(`UsageCallback`), which adds each call's usage to the node that is running
in the current context. Nothing leaves the process: no tracing service or
account is needed.
"""
from __future__ import annotations

import contextvars
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from langchain_core.callbacks import BaseCallbackHandler

_current: contextvars.ContextVar[dict | None] = contextvars.ContextVar("recon_trace", default=None)


def _usage_from_result(response) -> tuple[int, int]:
    """Read input/output tokens from an LLMResult, across provider formats."""
    inp = out = 0
    for gens in getattr(response, "generations", None) or []:
        for g in gens:
            meta = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
            inp += int(meta.get("input_tokens", 0) or 0)
            out += int(meta.get("output_tokens", 0) or 0)
    if not (inp or out):
        usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
        inp = int(usage.get("prompt_tokens", 0) or 0)
        out = int(usage.get("completion_tokens", 0) or 0)
    return inp, out


_lock = threading.Lock()


class UsageCallback(BaseCallbackHandler):
    """Adds each LLM call's token usage to the current node's trace entry."""

    def on_llm_end(self, response, **kwargs: Any) -> None:
        entry = _current.get()
        if entry is None:
            return
        inp, out = _usage_from_result(response)
        with _lock:  # calls from worker threads add to the same entry
            entry["llm_calls"] += 1
            entry["input_tokens"] += inp
            entry["output_tokens"] += out


class Pool(ThreadPoolExecutor):
    """A thread pool whose tasks see the caller's trace entry, so LLM calls
    made in worker threads are counted for the step that started them
    (plain threads start with an empty context)."""

    def submit(self, fn, /, *args, **kwargs):
        ctx = contextvars.copy_context()
        return super().submit(ctx.run, fn, *args, **kwargs)


USAGE_CALLBACK = UsageCallback()


def traced(name: str, fn: Callable[[dict], dict]) -> Callable[[dict], dict]:
    """Wrap a graph node so it appends a timing and token entry to state['trace']."""

    def wrapper(state: dict) -> dict:
        entry = {"node": name, "ms": 0.0, "llm_calls": 0, "input_tokens": 0, "output_tokens": 0}
        token = _current.set(entry)
        start = time.perf_counter()
        try:
            result = fn(state)
        finally:
            entry["ms"] = round((time.perf_counter() - start) * 1000, 1)
            _current.reset(token)
        result = dict(result or {})
        result["trace"] = list(state.get("trace") or []) + [entry]
        return result

    wrapper.__name__ = f"traced_{name}"
    return wrapper


def summarize(trace: list[dict]) -> dict:
    """Totals over a run's trace."""
    return {
        "ms": round(sum(e.get("ms", 0) for e in trace), 1),
        "llm_calls": sum(e.get("llm_calls", 0) for e in trace),
        "input_tokens": sum(e.get("input_tokens", 0) for e in trace),
        "output_tokens": sum(e.get("output_tokens", 0) for e in trace),
    }
