"""Relevance ranking (src/relevance.py) with a fake embedder."""
import numpy as np

from src import relevance
from src.state import Paper


class _Emb:
    """Unit vectors whose angle to the question is set by the paper title: 'sim=0.42'."""
    def encode(self, texts):
        out = []
        for t in texts:
            if "sim=" in t:
                s = float(t.split("sim=")[1].split()[0].strip("."))
                out.append([s, (1 - s * s) ** 0.5])
            else:
                out.append([1.0, 0.0])
        return np.array(out)


def _p(i, sim, year=2023, cites=10):
    return Paper(title=f"P{i} sim={sim}", abstract="", year=year, citation_count=cites, paper_id=f"p{i}")


def _use(monkeypatch):
    monkeypatch.setattr("src.embeddings.get_embedder", lambda: _Emb())


def test_off_topic_papers_are_dropped_even_when_recent_and_highly_cited(monkeypatch):
    _use(monkeypatch)
    on = _p(1, 0.42, year=2016, cites=200)
    junk = _p(2, 0.10, year=2025, cites=50000)  # high recency and authority, unrelated
    out = relevance.rank([junk, on, _p(3, 0.35), _p(4, 0.33)], "question", floor=0.30)
    assert junk not in out and on in out
    assert all(p.relevance >= 0.30 for p in out)


def test_cap_and_order(monkeypatch):
    _use(monkeypatch)
    papers = [_p(i, 0.31 + i / 100) for i in range(20)]
    out = relevance.rank(papers, "q", limit=5, floor=0.30)
    assert len(out) == 5
    assert [p.hybrid_score for p in out] == sorted((p.hybrid_score for p in out), reverse=True)


def test_narrow_question_keeps_the_closest_few(monkeypatch):
    _use(monkeypatch)
    out = relevance.rank([_p(1, 0.28), _p(2, 0.25), _p(3, 0.22), _p(4, 0.05)], "q", floor=0.30)
    assert [p.paper_id for p in out] and "p4" not in {p.paper_id for p in out}
    assert len(out) == 3


def test_empty():
    assert relevance.rank([], "q") == []


def test_preprint_and_published_copy_are_merged():
    a = Paper(title="A Study of X", abstract="", year=2024, citation_count=50, paper_id="a", doi="10.1/a")
    b = Paper(title="A study of X.", abstract="text", year=2024, citation_count=3, paper_id="b", doi="10.2/b", pdf_url="https://x/p")
    out = relevance.merge_same_title([b, a, _p(1, 0.4)])
    assert len(out) == 2
    assert out[0].paper_id == "a" and out[0].pdf_url == "https://x/p" and out[0].abstract == "text"
