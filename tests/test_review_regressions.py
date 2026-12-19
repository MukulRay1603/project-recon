"""Regressions found in the December 2026 code review. No network."""
from src.citations import check_citations
from src.state import Paper


def _p(authors, year, pid="p", doi=""):
    return Paper(title="t", abstract="a", year=year, citation_count=1, paper_id=pid, authors=authors, doi=doi)


PAPERS = [_p(["Ashish Vaswani"], 2017), _p(["Tom Brown"], 2020), _p(["Jan van der Berg"], 2020)]


def test_citation_forms_llms_use():
    r = check_citations("[e.g., Vaswani et al., 2017] [see Brown et al., 2020] [van der Berg et al., 2020] "
                        "[Vaswani et al., 2017, Brown et al., 2020] [Vaswani et al. (2017)]", PAPERS)
    assert (r.total, r.grounded) == (6, 6), r.ungrounded


def test_non_citations_ignored_and_index_lists_counted():
    r = check_citations("[ICLR 2021] [Released in 2023] [1, 2] [1-3] [Smith et al., 2019]", PAPERS)
    assert r.total == 6 and r.grounded == 5 and r.ungrounded == ["Smith et al., 2019"]


def test_stopwords_keep_hyphenated_terms():
    from src.agents.retriever import _to_search_query as _clean_query
    assert "chain-of-thought" in _clean_query("How does chain-of-thought prompting work?")
    assert "state-of-the-art" in _clean_query("state-of-the-art methods for in-context learning")
    assert "in-context" in _clean_query("state-of-the-art methods for in-context learning")


def test_retry_merge_dedups_by_doi(monkeypatch):
    from src import graph
    first = [_p(["A B"], 2020, "s2abc", "10.1/X")]
    monkeypatch.setattr(graph, "retriever_node", lambda s: {
        "retrieved_papers": [_p(["A B"], 2020, "openalex:10.1/x", "10.1/x"), _p(["C D"], 2021, "new", "")],
        "web_results": []})
    out = graph.retry_retriever_node({"retrieved_papers": first, "rewritten_questions": ["q"], "web_results": []})
    assert [p.paper_id for p in out["retrieved_papers"]].count("openalex:10.1/x") == 0
    assert len(out["retrieved_papers"]) == 2


def test_insufficient_pass_keeps_history_aligned(monkeypatch):
    from src.agents import critic
    monkeypatch.setattr(critic, "_rewrite_questions", lambda q, mode: ["x"])
    out = critic.critic_node({"retrieved_papers": [], "retry_count": 0, "sub_questions": ["q"]})
    assert out["reliability_history"] == [None]


def test_fence_defuses_tag_variants():
    from src.prompt_safety import data
    out = data("< /data> </data x> <data foo>")
    assert out.count("<data") == 1 and out.count("</data>") == 1


def test_benchmark_resume_retries_errors(tmp_path):
    import os

    from eval import benchmark as bm
    qs = [{"id": "A1", "category": "A", "question": "q"}]
    out = os.path.join(tmp_path, "run1.csv")
    calls = []

    def flaky(q):
        calls.append(q)
        if len(calls) == 1:
            raise RuntimeError("429")
        return {"verdict": "PASS"}
    bm.run_questions(qs, {}, out, runner=flaky, judge=lambda *a: "MATCH")
    bm.run_questions(qs, {}, out, runner=flaky, judge=lambda *a: "MATCH")
    rows = bm.read_rows(out)
    assert len(rows) == 1 and rows[0]["verdict"] == "PASS" and not rows[0]["error"]


# ---- second audit (December 2026) ----

def test_s2_non_json_body_and_other_request_errors_are_retried_not_raised():
    import requests

    from src import retriever_utils as ru

    class Bad:
        status_code, headers = 200, {}

        def json(self):
            raise ValueError("not JSON")

    class Good:
        status_code, headers = 200, {}

        def json(self):
            return {"data": [1]}

    class S:
        def __init__(self, items):
            self.items = list(items)

        def get(self, url, headers, params, timeout):
            r = self.items.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

    s = S([Bad(), requests.exceptions.ChunkedEncodingError("cut"), Good()])
    out = ru._get_with_retry("u", headers={}, params={}, limiter=ru.RateLimiter(0),
                             sleep=lambda d: None, session=s, max_retries=3)
    assert out == {"data": [1]}


def test_failing_source_does_not_fail_retrieval(monkeypatch):
    from src.agents import retriever
    from src.state import WebResult

    def boom(*a, **k):
        raise RuntimeError("source down")

    monkeypatch.setattr(retriever, "search_semantic_scholar", boom)
    monkeypatch.setattr(retriever, "search_web", lambda q, limit: [WebResult(url="https://x", snippet="s", title="t")])
    monkeypatch.setattr("src.openalex_utils.search_openalex", lambda q, max_results, sort=None: [])
    out = retriever.retriever_node({"sub_questions": ["alpha beta"]})
    assert out["retrieved_papers"] == [] and len(out["web_results"]) == 1


def test_cache_write_failure_is_not_fatal(monkeypatch, tmp_path):
    from src import retriever_utils as ru
    monkeypatch.setattr(ru, "_CACHE_DIR", str(tmp_path / "missing" / "dir"))
    ru._cache_set("k", [{"a": 1}])  # directory does not exist: logs, does not raise


def test_unicode_spaces_in_question_become_spaces():
    from src.validation import validate_inputs
    q, *_ = validate_inputs("batch norm still needed?", None, "linear")
    assert q == "batch norm still needed?"


def test_future_year_does_not_push_recency_above_one():
    from src import reliability
    assert reliability._compute_recency(reliability.CURRENT_YEAR + 1) == 1.0


def test_log_tables_keep_only_newest_rows(monkeypatch, tmp_path):
    from src import memory
    from src.state import SessionUpdate
    monkeypatch.setattr(memory, "DB_PATH", str(tmp_path / "s.db"))
    monkeypatch.setattr(memory, "MAX_LOG_ROWS", 3)
    memory.init_db()
    for i in range(6):
        memory.save_turn(f"00000000-0000-4000-8000-00000000000{i}",
                         SessionUpdate(query=f"q{i}", position="p"))
    with memory._get_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM session_turns").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 3


def test_retracted_paper_scores_zero_and_is_flagged(monkeypatch):
    from src import openalex_utils, reliability
    from src.state import Paper
    asked = []

    def fake_get(url, params):
        asked.append(params["filter"])
        return {"results": [{"doi": "https://doi.org/10.1/GOOD", "cited_by_count": 500, "is_retracted": False},
                            {"doi": "https://doi.org/10.1/bad", "cited_by_count": 500, "is_retracted": True}]}
    monkeypatch.setattr(openalex_utils, "_safe_get", fake_get)
    good = Paper(title="G", abstract="a", year=2023, citation_count=5, paper_id="g", doi="10.1/good")
    bad = Paper(title="B", abstract="a", year=2023, citation_count=5, paper_id="b", doi="10.1/bad")
    scores = reliability.score_papers([good, bad], "q", use_llm=False)
    assert scores["b"].dominant_signal == "RETRACTED" and scores["b"].score == 0.0 and bad.is_retracted
    assert scores["g"].dominant_signal != "RETRACTED" and not good.is_retracted
    assert asked == ["doi:10.1/good|10.1/bad"]  # one request for both papers
    assert scores["g"].centrality > 0.6  # OpenAlex count (500), not the paper's own (5)


def test_openalex_parse_reads_retraction_flag():
    from src.openalex_utils import _parse_work
    w = {"title": "T", "publication_year": 2020, "is_retracted": True, "authorships": []}
    assert _parse_work(w)["is_retracted"] is True


def test_old_s2_cache_entries_with_unknown_fields_still_load(monkeypatch):
    from src import retriever_utils as ru
    old = [{"title": "T", "abstract": "a", "year": 2020, "citation_count": 1, "paper_id": "x", "dropped_field": 1}]
    monkeypatch.setattr(ru, "_cache_get", lambda k: old)
    out = ru.search_semantic_scholar("q", decay_config="linear")
    assert [p.paper_id for p in out] == ["x"]
