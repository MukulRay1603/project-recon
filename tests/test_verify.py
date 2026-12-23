"""Support check and citation stance (src/verify.py), with no network or model."""
import json

import pytest

from src import verify
from src.state import Paper


def _paper(i, **kw):
    base = dict(title=f"Paper {i}", abstract="Layer normalization inside residual blocks removes the need for warm-up.",
                year=2020, citation_count=10, paper_id=f"p{i}", authors=["Ann Lee"])
    base.update(kw)
    return Paper(**base)


ANSWER = """## Overview
Pre-LN transformers train without warm-up [Lee et al., 2020]. RMSNorm is cheaper [2].

## Key Findings
- **Post-LN** needs a warm-up stage [1, 2]
- Nothing cites here.

---
## Evidence Trust Summary
**[Lee et al., 2020]** ignored [1]
"""
LINKS = {"Lee et al., 2020": "P1", "2": "P2", "1": "P1", "W1": "W1"}


def test_cited_sentences_map_to_papers_and_skip_the_trust_summary():
    out = verify.cited_sentences(ANSWER, LINKS)
    assert out == [("Pre-LN transformers train without warm-up.", [0]),
                   ("RMSNorm is cheaper.", [1]),
                   ("Post-LN needs a warm-up stage", [0, 1])]


def test_web_and_unknown_citations_are_not_paper_targets():
    assert verify._targets("W1", LINKS) == []
    assert verify._targets("Nobody et al., 2001", LINKS) == []
    assert verify._targets("1-2", LINKS) == ["P1", "P2"]


def test_passages_overlap_and_cover_the_text():
    text = " ".join(f"w{i}" for i in range(200))
    ps = verify.passages(text, words=70, step=45)
    assert ps[0].split()[0] == "w0" and "w199" in ps[-1] and all(len(p.split()) <= 70 for p in ps)
    assert verify.passages("") == [] and verify.passages("a b") == ["a b"]


@pytest.mark.parametrize("host", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "localhost", "::1"])
def test_private_hosts_are_refused(host):
    assert verify._public_host(host) is False


class _Resp:
    def __init__(self, status=200, body=b"", headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}

    def iter_content(self, n):
        for i in range(0, len(self._body), n):
            yield self._body[i:i + n]

    def close(self):
        pass


class _Session:
    def __init__(self, responses):
        self.responses, self.urls = list(responses), []

    def get(self, url, **kw):
        self.urls.append(url)
        return self.responses.pop(0)


def test_pdf_download_checks_every_redirect(monkeypatch):
    monkeypatch.setattr(verify, "_public_host", lambda h: h != "internal.example")
    s = _Session([_Resp(302, headers={"Location": "http://internal.example/x.pdf"})])
    assert verify._download_pdf("https://arxiv.org/pdf/1", session=s) is None
    assert s.urls == ["https://arxiv.org/pdf/1"]  # the private address was never requested


def test_pdf_download_rejects_non_pdf_and_oversized(monkeypatch):
    monkeypatch.setattr(verify, "_public_host", lambda h: True)
    assert verify._download_pdf("https://x.org/a", session=_Session([_Resp(body=b"<html>")])) is None
    monkeypatch.setattr(verify, "MAX_PDF_BYTES", 10)
    assert verify._download_pdf("https://x.org/a", session=_Session([_Resp(body=b"%PDF" + b"0" * 50)])) is None
    monkeypatch.setattr(verify, "MAX_PDF_BYTES", 1000)
    assert verify._download_pdf("https://x.org/a", session=_Session([_Resp(body=b"%PDF-1.7 ok")])) == b"%PDF-1.7 ok"


def test_fulltext_off_switch(monkeypatch):
    monkeypatch.setenv("RECON_FULLTEXT", "0")
    assert verify.fulltext("https://arxiv.org/pdf/1") is None


def _fake_best(items, k=1):
    return [(ps[0] if ps else "", 0.8, ps[1:k]) for _, ps in items]


def test_support_check_uses_full_text_when_available_and_reads_llm_verdicts(monkeypatch):
    monkeypatch.setattr(verify, "_best_passages", _fake_best)
    papers = [_paper(1, pdf_url="https://arxiv.org/pdf/1"), _paper(2)]
    reply = json.dumps([{"claim_index": 1, "verdict": "supported", "reason": "says so"},
                        {"claim_index": 2, "verdict": "NOT SUPPORTED", "reason": "different"},
                        {"claim_index": 3, "verdict": "partial"}])
    rows = verify.support_check(ANSWER, LINKS, papers, invoke=lambda m: reply,
                                text_for=lambda p: "Full text body of the paper." if p.pdf_url else None)
    assert [(r["paper"], r["source"], r["verdict"]) for r in rows][:3] == [
        (0, "full text", "SUPPORTED"), (1, "abstract", "NOT_SUPPORTED"), (0, "full text", "PARTIAL")]
    assert verify.summary(rows)["checked"] == 3 and verify.summary(rows)["full_text"] >= 2


def test_support_check_without_llm_marks_unchecked(monkeypatch):
    monkeypatch.setattr(verify, "_best_passages", _fake_best)
    rows = verify.support_check(ANSWER, LINKS, [_paper(1), _paper(2)], invoke=lambda m: "no json here",
                                text_for=lambda p: None)
    assert rows and all(r["verdict"] == "UNCHECKED" for r in rows)


@pytest.mark.parametrize("text,stance", [
    ("We failed to replicate the gains reported by [12].", "contrasting"),
    ("These results are inconsistent with [4].", "contrasting"),
    ("Our findings are consistent with [7].", "supporting"),
    ("We use the optimizer of [3].", "mentioning"),
])
def test_cue_stance(text, stance):
    assert verify.cue_stance(text) == stance


def test_s2_reference_forms():
    assert verify._s2_ref(_paper(1, doi="10.48550/arXiv.2203.15556")) == "ARXIV:2203.15556"
    assert verify._s2_ref(_paper(1, doi="10.1038/nature16961")) == "DOI:10.1038/nature16961"
    assert verify._s2_ref(_paper(1, paper_id="a" * 40)) == "a" * 40
    assert verify._s2_ref(_paper(1, paper_id="W123")) is None


def test_citation_stance_counts_and_llm_overrides_keyword_guess():
    ctx = [{"text": "We failed to replicate their result.", "year": 2024, "title": "A", "paper_id": "a"},
           {"text": "Consistent with prior work, it helps.", "year": 2023, "title": "B", "paper_id": "b"},
           {"text": "We follow the setup of the paper.", "year": 2022, "title": "C", "paper_id": "c"}]
    papers = [_paper(1)]
    kw = verify.citation_stance(papers, [0], invoke=lambda m: "garbage", contexts_for=lambda p: ctx)
    assert kw[0]["contrasting"] == 1 and kw[0]["supporting"] == 1 and kw[0]["mentioning"] == 1
    assert kw[0]["method"] == "keyword"
    reply = json.dumps([{"item": 1, "stance": "mentioning"}, {"item": 2, "stance": "supporting"}])
    llm = verify.citation_stance(papers, [0], invoke=lambda m: reply, contexts_for=lambda p: ctx)
    assert llm[0]["contrasting"] == 0 and llm[0]["mentioning"] == 2 and llm[0]["method"] == "language model"


def test_verifier_node_never_fails_the_run(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(verify, "support_check", boom)
    monkeypatch.setattr(verify, "citation_stance", boom)
    out = verify.verifier_node({"synthesized_position": ANSWER, "citation_check": {"links": LINKS},
                                "retrieved_papers": [_paper(1)]})
    assert out == {"support_check": [], "citation_stance": {}}


def test_verifier_off_switch(monkeypatch):
    monkeypatch.setenv("RECON_VERIFY", "0")
    assert verify.verifier_node({}) == {"support_check": [], "citation_stance": {}}


def test_license_boilerplate_is_not_support():
    assert verify.cue_stance("Authorized licensed use limited to the terms of the license agreement with IEEE.") == "mentioning"
    assert verify.cue_stance("Our results agree with the findings of [3].") == "supporting"


def test_slow_pdfs_fall_back_to_the_abstract(monkeypatch):
    import threading
    monkeypatch.setenv("RECON_FULLTEXT_BUDGET_S", "1")
    release = threading.Event()
    out = verify._texts_within_budget([0, 1], lambda i: "text" if i == 0 else release.wait(30))
    release.set()
    assert out == {0: "text"}


def test_failed_download_is_tried_again(monkeypatch):
    tries = []
    monkeypatch.setattr(verify, "_download_pdf", lambda url, session=None: tries.append(url))
    assert verify.fulltext("https://x.org/retry.pdf") is None
    assert verify.fulltext("https://x.org/retry.pdf") is None
    assert len(tries) == 2


def test_pdf_reading_stops_at_the_deadline(monkeypatch):
    import time
    from types import SimpleNamespace

    import pypdf

    clock = [0.0]  # advances one second per page, so the test does not depend on machine speed
    monkeypatch.setattr(verify, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time, sleep=time.sleep))

    class Page:
        def extract_text(self):
            clock[0] += 1
            return "text"
    monkeypatch.setattr(pypdf, "PdfReader", lambda b: SimpleNamespace(pages=[Page()] * 30))
    monkeypatch.setattr(verify, "_download_pdf", lambda url, session=None: b"%PDF")
    assert verify.fulltext("https://x.org/slow-deadline.pdf", deadline=2.5) is None
    assert clock[0] == 3  # stopped at the first check past the deadline
    assert verify.fulltext("https://x.org/late-deadline.pdf", deadline=1) is None
    assert clock[0] == 3  # nothing was read once the time was up


def test_a_citation_used_as_a_name_stays_in_the_claim():
    from types import SimpleNamespace as P
    papers = [P(title="A", authors=["Jun Zhang", "Jue Wang", "Ke Chen"]), P(title="B", authors=["Heming Xia", "Tao Ge"])]
    links = {"Zhang et al., 2024": "P1", "Xia & Ge, 2023": "P2", "1": "P1", "2": "P2"}
    named = lambda s: verify.named_sentence(s, links, papers)  # noqa: E731
    assert named("- Papers such as [Zhang et al., 2024] test it, whereas [2] does not.") == \
        "Papers such as Zhang et al. test it, whereas Xia and Ge does not."
    assert named("[1] reports a speedup [2].") == "Zhang et al. reports a speedup."
    assert named("**Speed**: it is faster [1, 2], and lossless [Zhang et al., 2024].") == "Speed: it is faster, and lossless."
    out = verify.cited_sentences("Papers such as [1] and [2] test it.", links, papers)
    assert out == [("Papers such as and test it.", [0, 1], "Papers such as Zhang et al. and Xia and Ge test it.")]
