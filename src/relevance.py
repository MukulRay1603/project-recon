"""Rank retrieved papers against the user's question and drop off-topic ones.

Sources are searched with short keyword queries built from sub-questions, so
they return many papers that only share a word with the question: in one
recorded run, "batch" brought back papers on batch air flotation, graduate
batches and the Black Death. Those papers lowered the mean reliability, which
made the critic return STALE and search again for more of the same.

This module embeds every candidate once (title plus abstract), measures its
similarity to the original question, and keeps papers above a floor, best
first, up to a cap. One embedding batch replaces the per-source batches.
"""
from __future__ import annotations

import logging
import os
import re

from src.retriever_utils import hybrid_score

logger = logging.getLogger(__name__)


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# Cosine similarity with all-MiniLM-L6-v2 between the question and a paper's
# title and abstract. Chosen from recorded runs (see README): on-topic papers
# scored 0.33 to 0.47, off-topic keyword matches mostly below 0.30.
RELEVANCE_FLOOR = _float_env("RECON_RELEVANCE_FLOOR", 0.30)
MAX_PAPERS = int(_float_env("RECON_MAX_PAPERS", 12))
MIN_KEEP = 3          # keep the best few even below the floor, if they are not far below it
SOFT_FLOOR = 0.20


def paper_text(p) -> str:
    return f"{p.title or ''}. {(p.abstract or '')[:1200]}".strip()


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def merge_same_title(papers: list) -> list:
    """One entry per title: a preprint and its published version have
    different DOIs. The most cited copy stays and takes a PDF link or
    abstract it lacks from the other."""
    best: dict[str, object] = {}
    for p in papers:
        key = _title_key(p.title) or f"id:{p.paper_id}"
        kept = best.get(key)
        if kept is None:
            best[key] = p
            continue
        keep, drop = (p, kept) if (p.citation_count or 0) > (kept.citation_count or 0) else (kept, p)
        keep.pdf_url = keep.pdf_url or drop.pdf_url
        keep.abstract = keep.abstract or drop.abstract
        keep.is_retracted = keep.is_retracted or drop.is_retracted
        best[key] = keep
    return list(best.values())


def rank(papers: list, question: str, decay_config: str = "linear",
         limit: int | None = None, floor: float | None = None) -> list:
    """Score `papers` against `question`, set `relevance` and `hybrid_score`
    on each, and return the kept papers, best first."""
    if not papers:
        return []
    papers = merge_same_title(papers)
    limit = MAX_PAPERS if limit is None else limit
    floor = RELEVANCE_FLOOR if floor is None else floor
    from src.embeddings import cosine_to_query, get_embedder

    vecs = get_embedder().encode([question] + [paper_text(p) for p in papers])
    sims = cosine_to_query(vecs[0], vecs[1:])
    for p, s in zip(papers, sims):
        p.relevance = round(float(s), 4)
        p.hybrid_score = hybrid_score(float(s), p.year or 0, p.citation_count or 0, decay_config)
    ordered = sorted(papers, key=lambda p: p.hybrid_score, reverse=True)
    kept = [p for p in ordered if p.relevance >= floor]
    if len(kept) < MIN_KEEP:  # a narrow question: keep the closest few rather than nothing
        extra = sorted((p for p in ordered if SOFT_FLOOR <= p.relevance < floor),
                       key=lambda p: p.relevance, reverse=True)
        kept = sorted(kept + extra[:MIN_KEEP - len(kept)], key=lambda p: p.hybrid_score, reverse=True)
    dropped = len(papers) - len(kept)
    if dropped:
        logger.info(f"Relevance: kept {min(len(kept), limit)} of {len(papers)} papers "
                    f"(floor {floor:.2f}, cap {limit})")
    return kept[:limit]
