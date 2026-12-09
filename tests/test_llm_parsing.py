"""Schema validation of LLM replies. No network."""
from src import llm_parsing as lp


def test_object_parse_handles_fences_and_think_blocks():
    raw = '<think>hmm {"contradicts": false}</think>```json\n{"contradicts": true, "reason": "r"}\n```'
    v = lp.parse_object(raw, lp.ContradictionVerdict)
    assert v.contradicts is True and v.reason == "r"


def test_object_parse_rejects_wrong_types():
    assert lp.parse_object('{"contradicts": "maybe"}', lp.ContradictionVerdict) is None
    assert lp.parse_object("no json here", lp.ContradictionVerdict) is None


def test_array_parse_keeps_good_items_and_counts_bad():
    lp.reset_parse_stats()
    raw = """[
      {"text": "A works", "source_title": "P", "source_year": "unknown", "confidence": "HIGH"},
      {"text": "", "confidence": "high"},
      {"text": "B fails", "source_year": 2023, "confidence": "certain"},
      {"text": "C holds", "source_year": 2021, "flagged": true}
    ]"""
    claims = lp.parse_array(raw, lp.ClaimItem)
    assert [c.text for c in claims] == ["A works", "C holds"]
    assert claims[0].source_year is None and claims[0].confidence == "high"
    assert lp.parse_stats()["ClaimItem"]["bad_items"] == 2


def test_coherence_is_clamped_and_index_validated():
    items = lp.parse_array('[{"paper_index": 1, "coherence": 3}, {"paper_index": 0, "coherence": 0.5}]',
                           lp.CoherenceItem)
    assert [(i.paper_index, i.coherence) for i in items] == [(1, 1.0)]


def test_string_array_drops_non_strings_and_blanks():
    assert lp.parse_string_array('["kv cache", 3, "  ", "quantization"]') == ["kv cache", "quantization"]


def test_invoke_parsed_retries_once_then_succeeds():
    lp.reset_parse_stats()
    replies = iter(["sorry, here you go", '["query one"]'])
    seen = []

    def invoke(messages):
        seen.append(len(messages))
        return next(replies)

    out = lp.invoke_parsed(invoke, ["sys", "user"], lp.parse_string_array, schema="StringArray")
    assert out == ["query one"]
    assert seen == [2, 3]  # second call carries the reminder message
    assert lp.parse_stats()["StringArray"]["retries"] == 1


def test_invoke_parsed_gives_up_after_retry():
    calls = []
    out = lp.invoke_parsed(lambda m: calls.append(1) or "nope", ["m"], lp.parse_string_array,
                           schema="StringArray")
    assert out == [] and len(calls) == 2


def test_claim_extraction_survives_one_bad_year(monkeypatch):
    from src.agents import synthesizer

    class LLM:
        def invoke(self, messages):
            class R:
                content = ('[{"text": "x", "source_year": "n/a", "confidence": "low"},'
                           ' {"text": "y", "source_year": 2022}]')
            return R()

    monkeypatch.setattr(synthesizer, "get_llm", lambda: LLM())
    claims = synthesizer._extract_claims("pos", [], False)
    assert [(c.text, c.source_year) for c in claims] == [("x", 0), ("y", 2022)]
