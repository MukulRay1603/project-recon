"""Rate limiter, retry/backoff and parallel retrieval tests. No network."""
import threading
import time

import requests

from src import retriever_utils as ru
from src.agents import retriever
from src.state import Paper, WebResult


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def clock(self):
        return self.t

    def sleep(self, d):
        self.sleeps.append(round(d, 3))
        self.t += d


def test_rate_limiter_spaces_requests():
    c = FakeClock()
    lim = ru.RateLimiter(1.0, clock=c.clock, sleep=c.sleep)
    for _ in range(3):
        lim.wait()
    assert c.sleeps == [1.0, 1.0]  # first call free, then 1s apart


def test_rate_limiter_is_shared_across_threads():
    lim = ru.RateLimiter(0.05)
    starts = []
    lock = threading.Lock()

    # Check the slots the limiter reserved, not wall-clock times taken after
    # wait() returns: those depend on thread scheduling and made this test
    # flaky on a loaded machine.
    def worker():
        start = lim.wait()
        with lock:
            starts.append(start)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    starts.sort()
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert all(g >= 0.05 - 1e-9 for g in gaps), gaps  # never closer than the interval


class Resp:
    def __init__(self, code, body=None, headers=None):
        self.status_code = code
        self._body = body or {}
        self.headers = headers or {}

    def json(self):
        return self._body


class Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def get(self, url, headers, params, timeout):
        self.calls += 1
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


NOLIMIT = ru.RateLimiter(0)


def test_retry_on_429_then_success_honors_retry_after():
    sleeps = []
    s = Session([Resp(429, headers={"Retry-After": "5"}), Resp(200, {"data": [1]})])
    out = ru._get_with_retry("u", headers={}, params={}, limiter=NOLIMIT, sleep=sleeps.append, session=s, max_retries=3)
    assert out == {"data": [1]}
    assert sleeps == [5.0]


def test_retry_on_timeout_with_exponential_backoff():
    sleeps = []
    s = Session([requests.exceptions.Timeout("t"), requests.exceptions.ConnectionError("c"),
                 Resp(503), Resp(200, {"ok": True})])
    out = ru._get_with_retry("u", headers={}, params={}, limiter=NOLIMIT, sleep=sleeps.append,
                             session=s, max_retries=3)
    assert out == {"ok": True}
    assert sleeps == [1.0, 2.0, 4.0]


def test_gives_up_after_max_retries():
    sleeps = []
    s = Session([Resp(500)] * 4)
    assert ru._get_with_retry("u", headers={}, params={}, limiter=NOLIMIT,
                              sleep=sleeps.append, session=s, max_retries=3) is None
    assert s.calls == 4


def test_no_retry_on_client_error():
    s = Session([Resp(400)])
    assert ru._get_with_retry("u", headers={}, params={}, limiter=NOLIMIT, sleep=lambda d: None, session=s) is None
    assert s.calls == 1


def _fake_sources(monkeypatch, delay=0.0):
    def fake_s2(query, limit, decay_config, **kw):
        time.sleep(delay)
        # Overlapping ids across questions to exercise dedup
        return [Paper(title=f"{query}-{k}", abstract="a", year=2023, citation_count=1,
                      paper_id=f"id-{k}" if k == 0 else f"{query}-{k}", hybrid_score=0.5)
                for k in range(2)]

    def fake_web(q, limit):
        time.sleep(delay)
        return [WebResult(url=f"http://{q}", snippet="s", title="t")]

    monkeypatch.setattr(retriever, "search_semantic_scholar", fake_s2)
    monkeypatch.setattr(retriever, "search_web", fake_web)
    monkeypatch.setattr("src.openalex_utils.search_openalex", lambda q, max_results, sort=None: [])


def test_parallel_retrieval_matches_sequential(monkeypatch):
    _fake_sources(monkeypatch)
    state = {"sub_questions": ["alpha beta", "gamma delta", "epsilon zeta"]}
    monkeypatch.setattr(retriever, "RETRIEVAL_WORKERS", 1)
    seq = retriever.retriever_node(dict(state))
    monkeypatch.setattr(retriever, "RETRIEVAL_WORKERS", 3)
    par = retriever.retriever_node(dict(state))
    assert [p.paper_id for p in seq["retrieved_papers"]] == [p.paper_id for p in par["retrieved_papers"]]
    assert [r.url for r in seq["web_results"]] == [r.url for r in par["web_results"]]
    # id-0 is returned for every question but kept once
    assert sum(p.paper_id == "id-0" for p in par["retrieved_papers"]) == 1


def test_parallel_retrieval_is_faster_with_io_latency(monkeypatch):
    _fake_sources(monkeypatch, delay=0.1)
    state = {"sub_questions": ["a", "b", "c"]}
    monkeypatch.setattr(retriever, "RETRIEVAL_WORKERS", 1)
    t0 = time.perf_counter()
    retriever.retriever_node(dict(state))
    seq = time.perf_counter() - t0
    monkeypatch.setattr(retriever, "RETRIEVAL_WORKERS", 3)
    t0 = time.perf_counter()
    retriever.retriever_node(dict(state))
    par = time.perf_counter() - t0
    assert par < seq * 0.6, (seq, par)


class _FakeEmbedder:
    """Maps text to a 2-d vector: similar if it mentions 'cache'."""
    def encode(self, texts):
        import numpy as np
        return np.array([[1.0, 0.0] if "cache" in t.lower() else [0.0, 1.0] for t in texts])


def test_openalex_results_get_real_similarity_and_drop_incomplete(monkeypatch):
    monkeypatch.setattr(ru, "get_embedder", lambda: _FakeEmbedder())
    rows = [
        {"title": "Unrelated", "abstract": "graphs", "year": 2024, "citation_count": 5, "paper_id": "a", "doi": "10.1/a"},
        {"title": "KV cache paper", "abstract": "kv cache compression", "year": 2024, "citation_count": 5,
         "paper_id": "b", "doi": "10.1/b", "authors": "X, Y"},
        {"title": "No year", "abstract": "cache", "year": None, "paper_id": "c"},
    ]
    papers = ru.openalex_to_papers("kv cache", rows)
    assert [p.paper_id for p in papers] == ["b", "a"]  # ranked by similarity, incomplete row dropped
    assert papers[0].hybrid_score > papers[1].hybrid_score
    assert papers[0].authors == ["X", "Y"] and papers[0].source == "openalex"


def test_retriever_dedups_same_doi_across_sources(monkeypatch):
    _fake_sources(monkeypatch)
    monkeypatch.setattr(ru, "get_embedder", lambda: _FakeEmbedder())
    s2_paper = Paper(title="S2 copy", abstract="a", year=2023, citation_count=1, paper_id="s2-x",
                     doi="10.9/SAME", hybrid_score=0.9)
    monkeypatch.setattr(retriever, "search_semantic_scholar", lambda q, limit, decay_config, **kw: [s2_paper])
    monkeypatch.setattr("src.openalex_utils.search_openalex", lambda q, max_results, sort=None: [
        {"title": "OA copy", "abstract": "a", "year": 2023, "citation_count": 1,
         "paper_id": "openalex:10.9/same", "doi": "10.9/same"}])
    out = retriever.retriever_node({"sub_questions": ["q one"]})
    assert [p.paper_id for p in out["retrieved_papers"]] == ["s2-x"]


def test_web_search_uses_tavily_first_only_with_a_key(monkeypatch):
    calls = []
    hit = [WebResult(url="https://x", snippet="s", title="t")]
    monkeypatch.setattr(ru, "_ddg_search", lambda q, n: calls.append("ddg") or hit)
    monkeypatch.setattr(ru, "_tavily_search", lambda q, n: calls.append("tavily") or hit)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    ru.search_web("q", use_cache=False)
    monkeypatch.setenv("TAVILY_API_KEY", "dummy")
    ru.search_web("q", use_cache=False)
    assert calls == ["ddg", "tavily"]
    monkeypatch.setattr(ru, "_tavily_search", lambda q, n: calls.append("tavily") or [])
    assert ru.search_web("q", use_cache=False) == hit and calls[-2:] == ["tavily", "ddg"]
