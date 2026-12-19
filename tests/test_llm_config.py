from src.agents import critic, planner, synthesizer
from src.llm_config import LLM_MAX_RETRIES, LLM_TIMEOUT_S


def test_all_llm_clients_have_timeout_and_bounded_retries(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-not-used")  # client is built, never called
    for mod in (critic, planner, synthesizer):
        monkeypatch.setattr(mod, "_llm", None)
        llm = mod.get_llm()
        assert llm.request_timeout == LLM_TIMEOUT_S
        assert llm.max_retries == LLM_MAX_RETRIES


def test_reasoning_effort_only_for_gpt_oss(monkeypatch):
    from src import llm_config
    assert llm_config._effort("openai/gpt-oss-120b", None) == llm_config.REASONING_EFFORT
    assert llm_config._effort("openai/gpt-oss-120b", "medium") == "medium"
    assert llm_config._effort("llama-3.3-70b-versatile", "low") is None
    assert llm_config._effort("openai/gpt-oss-20b", "bogus") is None
