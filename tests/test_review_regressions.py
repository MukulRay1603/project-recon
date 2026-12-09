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
