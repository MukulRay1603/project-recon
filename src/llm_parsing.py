"""Schema validation for LLM replies.

The agents ask the LLM for JSON. Before this module each agent pulled JSON
out with a regex and read fields with `dict.get`, so one bad field (for
example `"source_year": "unknown"`) raised and dropped every claim in the
reply, and out-of-range numbers went straight into scores.

Here each reply shape is a Pydantic model. Arrays are validated item by
item: a bad item is skipped and counted, the rest are kept. Callers can ask
for one retry when nothing valid came back. Parse failures are counted per
schema so they can be reported (see `parse_stats()`).
"""
from __future__ import annotations

import json
import logging
import re
import threading
from typing import Callable, Literal, Optional, TypeVar

from pydantic import BaseModel, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_stats_lock = threading.Lock()
_stats: dict[str, dict[str, int]] = {}


def _count(schema: str, key: str, n: int = 1) -> None:
    with _stats_lock:
        _stats.setdefault(schema, {"ok": 0, "bad_items": 0, "failed": 0, "retries": 0})[key] += n


def parse_stats() -> dict[str, dict[str, int]]:
    """Snapshot of parse outcomes per schema since start (or last reset)."""
    with _stats_lock:
        return {k: dict(v) for k, v in _stats.items()}


def reset_parse_stats() -> None:
    with _stats_lock:
        _stats.clear()


# --- Reply schemas -----------------------------------------------------------

class ContradictionVerdict(BaseModel):
    contradicts: bool
    reason: str = ""


class CoherenceItem(BaseModel):
    paper_index: int = Field(ge=1)
    coherence: float
    reason: str = ""

    @field_validator("coherence")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return min(1.0, max(0.0, v))


class ClaimItem(BaseModel):
    text: str = Field(min_length=1)
    source_title: str = ""
    source_year: Optional[int] = None
    confidence: Literal["high", "medium", "low"] = "medium"
    flagged: bool = False

    @field_validator("confidence", mode="before")
    @classmethod
    def _lower(cls, v):
        return str(v).strip().lower() if v is not None else "medium"

    @field_validator("source_year", mode="before")
    @classmethod
    def _year(cls, v):
        try:
            year = int(v)
        except (TypeError, ValueError):
            return None
        return year if 1900 <= year <= 2100 else None


# --- Extraction ------------------------------------------------------------------

def _extract(raw: str, opener: str, closer: str) -> Optional[str]:
    """First `opener ... closer` span, after removing code fences and
    reasoning blocks some models emit."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL)
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find(opener)
    end = text.rfind(closer)
    if start == -1 or end <= start:
        return None
    return text[start:end + 1]


def parse_object(raw: str, model: type[T]) -> Optional[T]:
    """Parse one JSON object reply into `model`, or None."""
    span = _extract(raw, "{", "}")
    try:
        result = model.model_validate(json.loads(span)) if span else None
    except (json.JSONDecodeError, ValidationError) as e:
        logger.debug(f"{model.__name__} parse failed: {e}")
        result = None
    _count(model.__name__, "ok" if result else "failed")
    return result


def parse_array(raw: str, model: type[T]) -> list[T]:
    """Parse a JSON array reply; invalid items are skipped and counted."""
    span = _extract(raw, "[", "]")
    try:
        data = json.loads(span) if span else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, list):
        _count(model.__name__, "failed")
        return []
    items, bad = [], 0
    for item in data:
        try:
            items.append(model.model_validate(item))
        except ValidationError:
            bad += 1
    if bad:
        _count(model.__name__, "bad_items", bad)
    _count(model.__name__, "ok" if items else "failed")
    return items


def parse_string_array(raw: str, min_len: int = 3) -> list[str]:
    """Parse a JSON array of non-empty strings (used for rewritten queries)."""
    span = _extract(raw, "[", "]")
    try:
        data = json.loads(span) if span else None
    except json.JSONDecodeError:
        data = None
    out = [s.strip() for s in data if isinstance(s, str) and len(s.strip()) >= min_len] if isinstance(data, list) else []
    _count("StringArray", "ok" if out else "failed")
    return out


def invoke_parsed(invoke: Callable[[list], str], messages: list, parse: Callable[[str], object],
                  schema: str, retries: int = 1):
    """Call the LLM and parse; on an empty parse, retry once with a reminder.

    `invoke` takes messages and returns reply text. Returns whatever `parse`
    returns on the last attempt (None or an empty list when nothing parsed).
    """
    from langchain_core.messages import HumanMessage

    result = parse(invoke(messages))
    attempt = 0
    while not result and attempt < retries:
        attempt += 1
        _count(schema, "retries")
        reminder = HumanMessage(content="Your previous reply could not be parsed. "
                                        "Reply with only the JSON, no other text.")
        result = parse(invoke(list(messages) + [reminder]))
    return result
