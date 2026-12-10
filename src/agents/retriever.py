import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

from src.state import ResearchState, Paper, WebResult
from src.retriever_utils import (
    search_semantic_scholar,
    search_web,
    build_citation_graph,
    openalex_to_papers,
)

load_dotenv()
logger = logging.getLogger(__name__)

# How many results to fetch per sub-question per source
S2_LIMIT_PER_QUESTION = 4
OA_LIMIT_PER_QUESTION = 3  # per OpenAlex list (two lists per sub-question)
WEB_LIMIT_PER_QUESTION = 3
# Sub-questions are retrieved concurrently. S2 calls still respect the
# process-wide rate limiter in retriever_utils; set to 1 for the old
# sequential behaviour.
RETRIEVAL_WORKERS = int(os.environ.get("RECON_RETRIEVAL_WORKERS", "3"))

def _to_search_query(question: str) -> str:
    """
    Convert a natural language question to a short keyword query for S2.
    Strips question words and keeps the core noun phrases.
    """
    import re
    # Remove question words and common filler. Matching is on whole words
    # only: the earlier substring version turned "whether" into "whe" and
    # "there" into "re", which degraded the Semantic Scholar query.
    stopwords = [
        "what are", "what is", "how does", "how do", "why is", "why are",
        "when did", "where is", "which are", "tell me about",
        "foundational papers on", "recent advances in", "open challenges in",
        "the current state of", "published in", "for llms", "in llms",
        "papers on", "research on", "advances in", "challenges in",
        "were", "was", "the", "a", "an", "in", "of", "for", "on",
    ]
    q = question.lower().strip().rstrip("?")
    for sw in stopwords:
        q = re.sub(rf"(?<![\w-]){re.escape(sw)}(?![\w-])", " ", q)
    # Collapse whitespace
    q = re.sub(r"\s+", " ", q).strip()
    # Cap at 6 words
    words = q.split()[:6]
    return " ".join(words)


# ---------------------------------------------------------------------------
# Retriever node — called by LangGraph
# ---------------------------------------------------------------------------
def retriever_node(state: ResearchState) -> ResearchState:
    """
    Reads:  sub_questions, decay_config
    Writes: retrieved_papers, web_results, citation_graph
    """
    sub_questions = state.get("sub_questions") or []
    decay_config = state.get("decay_config", "linear")

    if not sub_questions:
        logger.warning("Retriever received no sub-questions — returning empty")
        return {
            **state,
            "retrieved_papers": [],
            "web_results": [],
            "citation_graph": {},
        }

    all_papers: list[Paper] = []
    all_web: list[WebResult] = []
    seen_paper_ids: set[str] = set()
    seen_dois: set[str] = set()
    seen_urls: set[str] = set()

    from src import openalex_utils

    def _retrieve_one(indexed_question):
        i, question = indexed_question
        logger.info(f"Retriever: searching for sub-question {i+1}: {question[:60]}")
        keyword_query = _to_search_query(question) or question
        logger.info(f"  keyword query: '{keyword_query}'")
        # Each source is optional: a failure costs that source's papers, not the run.
        try:
            papers = search_semantic_scholar(
                keyword_query,
                limit=S2_LIMIT_PER_QUESTION,
                decay_config=decay_config,
            )
        except Exception as e:
            logger.warning(f"Semantic Scholar search failed for '{keyword_query[:40]}': {e}")
            papers = []
        # OpenAlex is queried for every sub-question, not only as a fallback:
        # without an S2 key the public S2 pool often answers 429, and OpenAlex
        # is free with a 10 requests/second per-IP limit.
        # Two OpenAlex lists: relevance-ranked finds recent work, most-cited
        # finds the foundational papers that relevance ranking alone missed
        # (measured: relevance-only gave 0 FOUNDATIONAL labels in 24 papers).
        oa_raw = []
        for sort in (None, "cited_by_count:desc"):
            try:
                oa_raw += openalex_utils.search_openalex(
                    keyword_query, max_results=OA_LIMIT_PER_QUESTION, sort=sort)
            except Exception as e:
                logger.warning(f"OpenAlex search failed for '{keyword_query[:40]}': {e}")
        try:
            oa_papers = openalex_to_papers(question, oa_raw, decay_config)
        except Exception as e:
            logger.warning(f"OpenAlex ranking failed for '{keyword_query[:40]}': {e}")
            oa_papers = []
        try:
            web_results = search_web(question, limit=WEB_LIMIT_PER_QUESTION)
        except Exception as e:
            logger.warning(f"Web search failed for '{question[:40]}': {e}")
            web_results = []
        return papers + oa_papers, web_results

    # Fetch in parallel; pool.map returns results in sub-question order, so
    # de-duplication below is deterministic and identical to a sequential loop.
    workers = max(1, min(RETRIEVAL_WORKERS, len(sub_questions)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        per_question = list(pool.map(_retrieve_one, enumerate(sub_questions)))

    for papers, web_results in per_question:
        for p in papers:
            doi = (p.doi or "").lower()
            if doi and doi in seen_dois:
                continue
            if p.paper_id and p.paper_id in seen_paper_ids:
                continue
            if doi:
                seen_dois.add(doi)
            if p.paper_id:
                seen_paper_ids.add(p.paper_id)
            all_papers.append(p)
        for r in web_results:
            if r.url and r.url not in seen_urls:
                seen_urls.add(r.url)
                all_web.append(r)

    # Sort papers by hybrid score descending
    all_papers.sort(key=lambda p: p.hybrid_score, reverse=True)

    # Build citation graph from retrieved papers
    citation_graph = build_citation_graph(all_papers)

    logger.info(
        f"Retriever complete: {len(all_papers)} papers, "
        f"{len(all_web)} web results, "
        f"{sum(len(v) for v in citation_graph.values())} citation edges"
    )

    return {
        **state,
        "retrieved_papers": all_papers,
        "web_results": all_web,
        "citation_graph": citation_graph,
    }