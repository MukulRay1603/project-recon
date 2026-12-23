import os
import threading
import time
import math
import hashlib
import json
import logging
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
# The embedding model is loaded lazily (src/embeddings.py), so importing
# this module in unit tests or CI loads no model.

from src.state import Paper, WebResult

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embedding model — loaded once at module level (CPU, fast)
# ---------------------------------------------------------------------------
def get_embedder():
    # Kept here so callers and tests can patch retriever_utils.get_embedder.
    from src.embeddings import get_embedder as _get

    return _get()


# ---------------------------------------------------------------------------
# Disk cache — prevents re-fetching on eval loop crashes
# ---------------------------------------------------------------------------
_CACHE_DIR = os.environ.get(
    "RECON_CACHE_DIR",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "cache")
)
try:
    os.makedirs(_CACHE_DIR, exist_ok=True)
except OSError as e:  # read-only disk: run without the cache
    logger.warning(f"Cache directory unavailable ({e}); continuing without a cache")

def _cache_key(text: str) -> str:
    # Cache file name only, not a security use of MD5.
    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()

def _cache_get(key: str) -> Optional[list]:
    path = os.path.join(_CACHE_DIR, f"{key}.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            # A corrupt cache entry should cost one refetch, not crash the run.
            logger.warning(f"Ignoring unreadable cache file {path}: {e}")
    return None

def _cache_set(key: str, data: list) -> None:
    path = os.path.join(_CACHE_DIR, f"{key}.json")
    # Write-then-rename so a parallel reader never sees a half-written file.
    tmp = f"{path}.{os.getpid()}.{id(data)}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except OSError as e:  # best effort: a full or read-only disk only loses the cache
        logger.warning(f"Could not write cache file {path}: {e}")
        try:
            os.remove(tmp)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Recency scoring — three formulas for ablation study
# ---------------------------------------------------------------------------
CURRENT_YEAR = datetime.now().year

def recency_score(year: int, decay_config: str = "linear") -> float:
    """
    Returns a 0–1 recency score for a paper given its publication year.
    decay_config: "none" | "linear" | "log"
    """
    if year is None or year == 0:
        return 0.0
    age = max(0, CURRENT_YEAR - year)

    if decay_config == "none":
        return 1.0
    elif decay_config == "linear":
        return max(0.0, 1.0 - (age / 20.0))
    elif decay_config == "log":
        return max(0.0, 1.0 - math.log1p(age) / math.log1p(20))
    else:
        return max(0.0, 1.0 - (age / 20.0))  # default to linear


def authority_score(citation_count: int) -> float:
    """Normalize citation count to 0–1 using log scale."""
    if citation_count <= 0:
        return 0.0
    return min(1.0, math.log1p(citation_count) / math.log1p(10000))


def hybrid_score(
    semantic_sim: float,
    year: int,
    citation_count: int,
    decay_config: str = "linear",
) -> float:
    """
    final_score = semantic_sim × 0.5 + recency × 0.3 + authority × 0.2
    Weights chosen by ablation study (see eval/).
    """
    r = recency_score(year, decay_config)
    a = authority_score(citation_count)
    return round(semantic_sim * 0.5 + r * 0.3 + a * 0.2, 4)


# ---------------------------------------------------------------------------
# Semantic Scholar rate limiting + retry
# ---------------------------------------------------------------------------


class RateLimiter:
    """Process-wide minimum spacing between request *starts*.

    Replaces the old fixed `time.sleep(3)` before every S2 call. The point is
    that the spacing is shared across threads: when sub-questions are
    retrieved in parallel, S2 requests still leave at most one per
    `min_interval` seconds, while embedding, web search and OpenAlex work
    overlap with the wait.
    """

    def __init__(self, min_interval: float, clock=time.monotonic, sleep=time.sleep):
        self.min_interval = min_interval
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> float:
        """Block until this caller's slot; return the reserved start time."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next_allowed)
            self._next_allowed = start + self.min_interval
        delay = start - now
        if delay > 0:
            self._sleep(delay)
        return start


def _default_s2_interval() -> float:
    # S2 with an API key: 1 request/second. Without a key requests share a
    # public pool, so keep the old conservative 3s spacing.
    override = os.getenv("S2_MIN_INTERVAL")
    if override:
        return float(override)
    return 1.05 if os.getenv("S2_API_KEY") else 3.0


S2_RATE_LIMITER = RateLimiter(_default_s2_interval())
S2_TIMEOUT = float(os.getenv("S2_TIMEOUT", "15"))
# Without a key the shared public pool is often saturated: in one live run
# all 12 attempts got 429, in a later pair of runs 11 of 12, and retries
# only added time. So
# without a key S2 gets a single attempt; OpenAlex carries retrieval.
# With a key, keep the longer retry budget.
S2_MAX_RETRIES = int(os.getenv("S2_MAX_RETRIES", "3" if os.getenv("S2_API_KEY") else "0"))
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _get_with_retry(url, *, headers, params, timeout=S2_TIMEOUT,
                    max_retries=S2_MAX_RETRIES, limiter=None, sleep=time.sleep, session=None):
    """GET with rate limiting, timeout and exponential backoff on 429/5xx and
    network errors. Honors Retry-After when present. Returns parsed JSON or
    None after the last attempt fails (callers treat None as "no results")."""
    import requests

    limiter = limiter or S2_RATE_LIMITER
    http = session or requests
    for attempt in range(max_retries + 1):
        limiter.wait()
        try:
            resp = http.get(url, headers=headers, params=params, timeout=timeout)
        except requests.exceptions.RequestException as e:
            logger.warning(f"S2 request error (attempt {attempt + 1}): {e}")
            resp = None
        if resp is not None:
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    logger.warning(f"S2 returned a body that is not JSON (attempt {attempt + 1})")
                    resp = None
            elif resp.status_code not in RETRYABLE_STATUS:
                logger.warning(f"S2 returned {resp.status_code}, not retrying")
                return None
            else:
                logger.warning(f"S2 returned {resp.status_code} (attempt {attempt + 1})")
        if attempt == max_retries:
            break
        backoff = 2.0 ** attempt
        retry_after = resp.headers.get("Retry-After") if resp is not None else None
        if retry_after:
            try:
                backoff = max(backoff, float(retry_after))
            except ValueError:
                pass
        sleep(min(backoff, 30.0))
    return None


# ---------------------------------------------------------------------------
# Semantic Scholar search
# ---------------------------------------------------------------------------
def search_semantic_scholar(
    query: str,
    limit: int = 5,
    decay_config: str = "linear",
    use_cache: bool = True,
    embed: bool = True,
) -> list[Paper]:
    """
    Search Semantic Scholar via direct HTTP request (avoids pagination bug).
    Returns a list of Paper objects sorted by hybrid_score descending.
    With embed=False the papers are returned unscored, for callers that rank
    all candidates together (src/relevance.py).
    """
    # v3: abstracts, PDF links and venues; the decay choice changes hybrid_score.
    cache_key = _cache_key(f"s2v3_{query}_{limit}_{decay_config}")
    if use_cache:
        cached = _cache_get(cache_key)
        if cached:
            fields = Paper.__dataclass_fields__
            try:
                papers = [Paper(**{k: v for k, v in p.items() if k in fields}) for p in cached]
                logger.info(f"S2 cache hit: {query[:50]}")
                return papers
            except (TypeError, AttributeError):
                logger.warning("S2 cache entry has an old format; fetching again")

    s2_key = os.getenv("S2_API_KEY")
    headers = {"x-api-key": s2_key} if s2_key else {}

    params = {
        "query": query,
        "limit": limit,
        "fields": "title,abstract,year,citationCount,authors,references,paperId,externalIds,venue,openAccessPdf",
    }

    data = _get_with_retry(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        headers=headers,
        params=params,
    )
    if data is None:
        logger.warning(f"S2 search failed for '{query}' after retries")
        return []

    raw_papers = data.get("data", [])
    if not raw_papers:
        return []

    texts = [r.get("abstract") or r.get("title") or "No abstract available" for r in raw_papers]
    if embed:
        from src.embeddings import cosine_to_query

        vecs = get_embedder().encode([query] + texts)  # one batch instead of one call per paper
        sims = cosine_to_query(vecs[0], vecs[1:])
    else:
        sims = [0.0] * len(raw_papers)

    papers = []
    for r, abstract, sim in zip(raw_papers, texts, sims):
        sim = float(sim)

        year = r.get("year") or 0
        citations = r.get("citationCount") or 0
        authors = [a["name"] for a in r.get("authors") or []]
        references = [
            ref["paperId"] for ref in (r.get("references") or [])
            if ref.get("paperId")
        ]

        ids = r.get("externalIds") or {}
        doi = ids.get("DOI", "") or ""
        pdf_url = (r.get("openAccessPdf") or {}).get("url") or ""
        if not pdf_url and ids.get("ArXiv"):
            pdf_url = f"https://arxiv.org/pdf/{ids['ArXiv']}"
        if not pdf_url.startswith(("https://", "http://")):
            pdf_url = ""
        paper = Paper(
            title=r.get("title") or "Untitled",
            abstract=r.get("abstract") or "",  # `abstract` above may be the title, used only for ranking
            year=year,
            citation_count=citations,
            paper_id=r.get("paperId") or "",
            authors=authors,
            references=references,
            doi=doi,
            hybrid_score=hybrid_score(sim, year, citations, decay_config),
            source="semantic_scholar",
            pdf_url=pdf_url,
            venue=r.get("venue") or "",
        )
        papers.append(paper)

    papers.sort(key=lambda p: p.hybrid_score, reverse=True)

    if use_cache:
        _cache_set(cache_key, [p.__dict__ for p in papers])

    return papers


def openalex_to_papers(query: str, results: list[dict], decay_config: str = "linear",
                       embed: bool = True) -> list[Paper]:
    """Turn OpenAlex search results into ranked Paper objects.

    Uses the same hybrid score as Semantic Scholar results, including real
    query-abstract similarity (the earlier code gave every OpenAlex paper a
    fixed similarity of 0.3). Results without a title or year are dropped.
    """
    rows = [r for r in results or [] if r.get("title") and r.get("year")]
    if not rows:
        return []
    if embed:
        from src.embeddings import cosine_to_query

        texts = [r.get("abstract") or r["title"] for r in rows]
        vecs = get_embedder().encode([query] + texts)
        sims = cosine_to_query(vecs[0], vecs[1:])
    else:
        sims = [0.0] * len(rows)
    papers = []
    for r, sim in zip(rows, sims):
        papers.append(Paper(
            title=r["title"],
            abstract=r.get("abstract") or "",
            year=int(r["year"]),
            citation_count=int(r.get("citation_count") or 0),
            paper_id=r.get("paper_id") or "",
            authors=[a.strip() for a in (r.get("authors") or "").split(",") if a.strip()],
            references=[],
            doi=r.get("doi") or "",
            hybrid_score=hybrid_score(float(sim), int(r["year"]), int(r.get("citation_count") or 0), decay_config),
            source="openalex",
            pdf_url=r.get("pdf_url") or "",
            venue=r.get("venue") or "",
            is_retracted=bool(r.get("is_retracted")),
        ))
    papers.sort(key=lambda p: p.hybrid_score, reverse=True)
    return papers


# ---------------------------------------------------------------------------
# DuckDuckGo web search (with Tavily fallback)
# ---------------------------------------------------------------------------
def search_web(
    query: str,
    limit: int = 5,
    use_cache: bool = True,
) -> list[WebResult]:
    """
    Search the web with Tavily when TAVILY_API_KEY is set, otherwise with
    DuckDuckGo; each is the other's fallback. Tavily goes first because
    DuckDuckGo timed out from a hosted server (about 14 s lost per question).
    Returns a list of WebResult objects.
    """
    cache_key = _cache_key(f"web_{query}_{limit}")
    if use_cache:
        cached = _cache_get(cache_key)
        if cached:
            logger.info(f"Web cache hit: {query[:50]}")
            return [WebResult(**r) for r in cached]

    results = _tavily_search(query, limit) if os.getenv("TAVILY_API_KEY") else []
    if not results:
        results = _ddg_search(query, limit)

    if use_cache and results:
        _cache_set(cache_key, [r.__dict__ for r in results])

    return results


def _ddg_search(query: str, limit: int) -> list[WebResult]:
    try:
        from ddgs import DDGS
        time.sleep(1)
        # Force English results, safesearch off, recent results
        search_query = f"{query} research paper arxiv"
        with DDGS() as ddgs:
            raw = list(ddgs.text(
                search_query,
                max_results=limit,
                # "wt-wt" made ddgs query a non-existent wt.wikipedia.org host.
                region="us-en",
                safesearch="moderate",
            ))
        results = []
        for r in raw:
            year = _infer_year(r.get("body", ""))
            results.append(WebResult(
                url=r.get("href", ""),
                snippet=r.get("body", "")[:500],
                title=r.get("title", ""),
                inferred_year=year,
                source="duckduckgo",
            ))
        return results
    except Exception as e:
        logger.warning(f"DDG error: {e}")
        return []


def _tavily_search(query: str, limit: int) -> list[WebResult]:
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        return []
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=tavily_key)
        response = client.search(query, max_results=limit)
        results = []
        for r in response.get("results", []):
            year = _infer_year(r.get("content", ""))
            results.append(WebResult(
                url=r.get("url", ""),
                snippet=r.get("content", "")[:500],
                title=r.get("title", ""),
                inferred_year=year,
                source="tavily",
            ))
        return results
    except Exception as e:
        logger.warning(f"Tavily error: {e}")
        return []


def _infer_year(text: str) -> Optional[int]:
    """Try to extract a 4-digit year (2000–2026) from a text snippet."""
    import re
    matches = re.findall(r"\b(20[0-2][0-9])\b", text)
    if matches:
        years = [int(y) for y in matches]
        return max(years)
    return None


# ---------------------------------------------------------------------------
# Citation graph builder
# ---------------------------------------------------------------------------
def build_citation_graph(papers: list[Paper]) -> dict:
    """
    Build a citation graph from retrieved papers.
    Returns {paper_id: [list of referenced paper_ids that are also in our set]}
    Only includes edges where both source and target are in our retrieved set.
    """
    paper_ids = {p.paper_id for p in papers}
    graph = {}
    for p in papers:
        graph[p.paper_id] = [
            ref for ref in p.references
            if ref in paper_ids
        ]
    return graph