"""Per-step tracing and token accounting. No network."""
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from src import tracing


def _result(inp, out):
    msg = AIMessage(content="x", usage_metadata={"input_tokens": inp, "output_tokens": out,
                                                 "total_tokens": inp + out})
    return LLMResult(generations=[[ChatGeneration(message=msg)]])


def test_traced_node_records_time_and_tokens():
    def node(state):
        tracing.USAGE_CALLBACK.on_llm_end(_result(100, 20))
        tracing.USAGE_CALLBACK.on_llm_end(_result(50, 5))
        return {**state, "x": 1}

    out = tracing.traced("critic", node)({"trace": [{"node": "planner"}]})
    entry = out["trace"][-1]
    assert [e["node"] for e in out["trace"]] == ["planner", "critic"]
    assert (entry["llm_calls"], entry["input_tokens"], entry["output_tokens"]) == (2, 150, 25)
    assert entry["ms"] >= 0 and out["x"] == 1


def test_usage_outside_a_node_is_ignored_and_openai_format_read():
    tracing.USAGE_CALLBACK.on_llm_end(_result(1, 1))  # no active node: no error
    legacy = LLMResult(generations=[[]], llm_output={"token_usage": {"prompt_tokens": 7, "completion_tokens": 3}})
    assert tracing._usage_from_result(legacy) == (7, 3)


def test_summarize_totals():
    trace = [{"ms": 10, "llm_calls": 1, "input_tokens": 5, "output_tokens": 2},
             {"ms": 5.5, "llm_calls": 2, "input_tokens": 1, "output_tokens": 1}]
    assert tracing.summarize(trace) == {"ms": 15.5, "llm_calls": 3, "input_tokens": 6, "output_tokens": 3}


def test_every_chat_model_carries_the_usage_callback(monkeypatch):
    from src import llm_config

    monkeypatch.setenv("GROQ_API_KEY", "dummy-not-used")
    monkeypatch.delenv("RECON_LLM_PROVIDER", raising=False)
    model = llm_config.get_chat_model()
    assert tracing.USAGE_CALLBACK in model.callbacks


def test_calls_in_worker_threads_count_for_the_step():
    from src import tracing

    class R:  # minimal LLMResult stand-in
        generations = []
        llm_output = {"token_usage": {"prompt_tokens": 3, "completion_tokens": 2}}

    def node(state):
        with tracing.Pool(max_workers=2) as pool:
            list(pool.map(lambda _: tracing.USAGE_CALLBACK.on_llm_end(R()), range(4)))
        return {}

    out = tracing.traced("critic", node)({})
    assert out["trace"][0]["llm_calls"] == 4 and out["trace"][0]["input_tokens"] == 12
