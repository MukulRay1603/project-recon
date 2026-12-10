"""Citation grounding check. No network."""
from src.citations import check_citations, citation_note
from src.state import Paper, WebResult


def _p(authors, year, i):
    return Paper(title=f"T{i}", abstract="a", year=year, citation_count=1, paper_id=f"p{i}", authors=authors)


PAPERS = [_p(["Ashish Vaswani", "Noam Shazeer"], 2017, 1), _p(["José Müller"], 2023, 2)]


def test_author_year_citations_are_matched_against_evidence():
    text = ("Attention works [Vaswani et al., 2017]. Compression helps [Muller, 2023]. "
            "Made up [Smith et al., 2021]. Wrong year [Vaswani et al., 2019].")
    r = check_citations(text, PAPERS)
    assert (r.total, r.grounded) == (4, 2)
    assert r.ungrounded == ["Smith et al., 2021", "Vaswani et al., 2019"]


def test_multiple_citations_in_one_bracket_and_index_refs():
    web = [WebResult(url="u", snippet="s", title="t")]
    text = "Both [Vaswani et al., 2017; Shazeer, 2017]. See [1], [2], [3], [W1] and [W2]."
    r = check_citations(text, PAPERS, web)
    assert r.total == 7 and r.grounded == 5
    assert r.ungrounded == ["3", "W2"]


def test_links_and_non_citations_are_ignored():
    r = check_citations("A [link](http://x) and an [optional] note.", PAPERS)
    assert r.total == 0 and r.grounded_rate is None and citation_note(r) == ""


def test_only_papers_shown_to_the_llm_count():
    many = [_p([f"Author{i} Name{i}"], 2020, i) for i in range(10)]
    r = check_citations("[Name9, 2020]", many, paper_window=8)
    assert r.grounded == 0


def test_note_lists_each_ungrounded_citation_once():
    r = check_citations("[Smith, 2021] and again [Smith, 2021]", PAPERS)
    note = citation_note(r)
    assert "2 of 2 citations" in note and note.count("[Smith, 2021]") == 1


def test_grounded_citations_link_to_their_source():
    web = [WebResult(url="u", snippet="s", title="t")]
    text = "A [Vaswani et al., 2017]. B [Muller, 2023]. C [2], [1, 2] and [W1]. D [Smith, 2020]."
    links = check_citations(text, PAPERS, web).links
    assert links == {"Vaswani et al., 2017": "P1", "Muller, 2023": "P2", "2": "P2", "1": "P1", "W1": "W1"}
