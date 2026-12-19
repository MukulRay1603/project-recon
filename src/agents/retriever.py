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
OA_LIMIT_PER_QUESTION = 5
OA_LIMIT_QUESTION = 8      # one extra OpenAlex search on the user's own question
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
        # Function words. Without them "Is batch normalization still needed
        # in modern transformers?" became "is batch normalization still needed
        # modern" and the 6-word cap cut "transformers", the word that mattered.
        "is", "are", "be", "been", "do", "does", "did", "can", "could", "should",
        "would", "will", "there", "whether", "still", "really", "actually", "nowadays",
        "today", "now", "it", "its", "this", "that", "these", "those", "and", "or",
        "to", "with", "by", "from", "at", "as", "than", "any", "how", "what", "why",
        "when", "which", "who", "we", "i", "you",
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

    def _safe(label, fn, *args, **kwargs):
        # Each source is optional: a failure costs that source's results, not the run.
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            logger.warning(f"{label} failed: {e}")
            return []

    # Every source call for every sub-question runs at once; Semantic Scholar
    # calls still queue on the shared rate limiter in retriever_utils. Papers
    # come back unscored and are ranked together below, in one embedding batch.
    # OpenAlex uses its relevance ranking only. A most-cited list used to run
    # as well, but sorting a keyword match by citations returned famous papers
    # on any topic (BERT, Adam, "Attention Is All You Need" for most ML
    # questions). The user's own question gets one extra OpenAlex search,
    # since the sub-questions are paraphrases of it.
    jobs = []
    original = state.get("original_query") or ""
    if original and not state.get("_retry"):
        oq = _to_search_query(original) or original
        jobs.append((0, "oa", lambda oq=oq: openalex_to_papers(
            oq, _safe("OpenAlex", openalex_utils.search_openalex, oq, max_results=OA_LIMIT_QUESTION),
            decay_config, embed=False)))
    for i, question in enumerate(sub_questions):
        kq = _to_search_query(question) or question
        logger.info(f"Retriever: sub-question {i+1}: {question[:60]} -> '{kq}'")
        jobs.append((i, "s2", lambda kq=kq: _safe("Semantic Scholar", search_semantic_scholar, kq,
                                                   limit=S2_LIMIT_PER_QUESTION, decay_config=decay_config,
                                                   embed=False)))
        jobs.append((i, "oa", lambda kq=kq: openalex_to_papers(
            kq, _safe("OpenAlex", openalex_utils.search_openalex, kq,
                      max_results=OA_LIMIT_PER_QUESTION), decay_config, embed=False)))
        jobs.append((i, "web", lambda q=question: _safe("Web search", search_web, q, limit=WEB_LIMIT_PER_QUESTION)))

    workers = max(1, min(RETRIEVAL_WORKERS * 4, len(jobs)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outputs = list(pool.map(lambda job: _safe("Source", job[2]), jobs))
    # Grouped back by sub-question, in order, so de-duplication is deterministic.
    per_question = [([], []) for _ in sub_questions]
    for (i, kind, _), out in zip(jobs, outputs):
        per_question[i][1 if kind == "web" else 0].extend(out or [])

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

    # Score every candidate against the user's question; drop off-topic ones.
    from src import relevance

    found = len(all_papers)
    all_papers = relevance.rank(all_papers, state.get("original_query") or " ".join(sub_questions),
                                decay_config)
    logger.info(f"Retriever: {found} candidates, {len(all_papers)} kept after relevance ranking")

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