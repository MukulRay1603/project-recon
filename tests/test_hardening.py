"""Tests for input validation, LLM provider config and audit fixes. No network."""
import importlib
import uuid

import pytest

from src import llm_config
from src.agents import critic, retriever
from src.state import Paper, Verdict


# --- LLM provider configuration ------------------------------------------

@pytest.fixture
def clean_llm_env(monkeypatch):
    for var in ("RECON_LLM_PROVIDER", "RECON_LLM_MODEL", "RECON_LLM_BASE_URL",
                "GROQ_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_default_provider_is_groq_with_supported_model(clean_llm_env):
    assert llm_config.provider() == "groq"
    # llama-3.3-70b-versatile was retired by Groq; never default to it again.
    assert llm_config.model_name() != "llama-3.3-70b-versatile"
    assert not llm_config.llm_configured()
    clean_llm_env.setenv("GROQ_API_KEY", "dummy")
    assert llm_config.llm_configured()


def test_unknown_provider_is_rejected(clean_llm_env):
    clean_llm_env.setenv("RECON_LLM_PROVIDER", "not-a-provider")
    with pytest.raises(llm_config.LLMConfigError):
        llm_config.provider()
    assert not llm_config.llm_configured()
    assert "not supported" in llm_config.missing_config_hint()


def test_ollama_needs_no_key(clean_llm_env):
    clean_llm_env.setenv("RECON_LLM_PROVIDER", "ollama")
    assert llm_config.llm_configured()


def test_openai_compatible_needs_key_and_model(clean_llm_env):
    clean_llm_env.setenv("RECON_LLM_PROVIDER", "openai")
    clean_llm_env.setenv("OPENAI_API_KEY", "dummy")
    assert not llm_config.llm_configured()  # no model set
    clean_llm_env.setenv("RECON_LLM_MODEL", "some-model")
    assert llm_config.llm_configured()


def test_model_override(clean_llm_env):
    clean_llm_env.setenv("RECON_LLM_MODEL", "openai/gpt-oss-20b")
    assert llm_config.model_name() == "openai/gpt-oss-20b"


# --- App input validation -------------------------------------------------

gr = pytest.importorskip("gradio")
app = importlib.import_module("app")


def test_overlong_query_is_refused_before_pipeline_runs():
    def boom(**k):
        raise AssertionError("pipeline must not run for invalid input")
    long_q = "x" * (app.MAX_QUERY_CHARS + 1)
    out = list(app.run_query(long_q, "", "linear", [], stream_fn=boom,
                             status={"llm": True, "s2_key": False}))
    assert "under 500 characters" in out[-1][0][-1]["content"]


def test_validate_inputs_normalises_values():
    q, sid, decay, err = app.validate_inputs("  what\x00 is\x1b RAG?  ", "../../etc", "evil")
    assert q == "what is RAG?"
    assert uuid.UUID(sid)  # replaced with a real UUID
    assert decay == "linear"
    assert err is None


def test_validate_inputs_keeps_valid_session_id():
    sid = str(uuid.uuid4())
    _, out_sid, decay, _ = app.validate_inputs("q", sid, "log")
    assert out_sid == sid and decay == "log"


# --- Retriever query building ---------------------------------------------

def test_search_query_removes_stopwords_as_whole_words_only():
    q = retriever._to_search_query("Is there consensus on whether the transformer was introduced?")
    assert q.split() == ["consensus", "transformer", "introduced"]
    assert "whe" not in q.split() and "re" not in q.split()


def test_search_query_keeps_the_topic_words_within_the_cap():
    q = retriever._to_search_query("Is batch normalization still needed in modern transformers?")
    assert q == "batch normalization needed modern transformers"


# --- Critic explanation text ------------------------------------------------

def _paper(i, year, score=0.9):
    return Paper(title=f"P{i}", abstract="a", year=year, citation_count=10,
                 paper_id=f"p{i}", hybrid_score=score)


def test_stale_notes_report_reliability_not_age_threshold(monkeypatch):
    from src.reliability import ReliabilityScore

    papers = [_paper(i, 2010) for i in range(4)]
    low = {p.paper_id: ReliabilityScore(0.2, 0.1, 0.0, 0.3, "SUPERSEDED", "r") for p in papers}
    monkeypatch.setattr(critic, "score_papers", lambda *a, **k: low)
    monkeypatch.setattr(critic, "_detect_contradictions", lambda p: [])
    monkeypatch.setattr(critic, "_rewrite_questions", lambda q, s: ["rewritten"])
    out = critic.critic_node({"retrieved_papers": papers, "retry_count": 0,
                              "sub_questions": ["q"], "original_query": "q"})
    assert out["critic_verdict"] == Verdict.STALE
    assert "mean reliability 0.20 < 0.50" in out["critic_notes"]
    assert "24 month threshold" not in out["critic_notes"]


# --- Reliability scorer ------------------------------------------------------

def test_coherence_from_llm_is_clamped(monkeypatch):
    from src import reliability

    class FakeLLM:
        def invoke(self, messages):
            class R:
                content = '[{"paper_index": 1, "coherence": 7}, {"paper_index": 2, "coherence": -3}, "junk"]'
            return R()

    monkeypatch.setattr(reliability, "get_chat_model", lambda **k: FakeLLM())
    scores = reliability._compute_coherence_batch([_paper(1, 2024), _paper(2, 2024)], "q")
    assert scores == [1.0, 0.0]
