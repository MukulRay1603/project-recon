"""HTTP API with a fake pipeline. No network, no LLM."""
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
from src.state import Paper  # noqa: E402


def fake_stream(**kwargs):
    p = Paper(title="P", abstract="a", year=2024, citation_count=3, paper_id="p1", doi="10.1/x")
    state = {"session_id": kwargs["session_id"], "trace": [{"node": "planner", "ms": 1.0}]}
    yield "planner", dict(state)
    state.update(critic_verdict="PASS", synthesized_position="answer [1]", retrieved_papers=[p],
                 paper_reliability_scores={"p1": {"score": 0.8, "dominant_signal": "CURRENT"}},
                 citation_check={"total": 1, "grounded": 1}, latency_ms=12.3)
    yield "__done__", state


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    monkeypatch.delenv("RECON_LLM_PROVIDER", raising=False)
    monkeypatch.setattr(api, "limiter", api.RateLimiter(limit=100))
    api.app.dependency_overrides[api._stream_fn] = lambda: fake_stream
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_health_reports_config_without_keys(client):
    body = client.get("/health").json()
    assert body["llm_configured"] is True and "dummy" not in str(body)


def test_research_returns_result(client):
    r = client.post("/research", json={"question": "What is RAG?"})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "PASS" and body["papers"][0]["label"] == "CURRENT"
    assert body["papers"][0]["doi"] == "10.1/x" and len(body["session_id"]) == 36


def test_validation_and_missing_key(client, monkeypatch):
    assert client.post("/research", json={"question": "x" * 600}).status_code == 400
    assert client.post("/research", json={"question": "   "}).status_code == 400
    monkeypatch.delenv("GROQ_API_KEY")
    r = client.post("/research", json={"question": "ok?"})
    assert r.status_code == 503 and "GROQ_API_KEY" in r.json()["detail"]


def test_pipeline_error_hides_internals(client):
    def broken(**k):
        raise RuntimeError("secret internal detail")
        yield  # pragma: no cover
    api.app.dependency_overrides[api._stream_fn] = lambda: broken
    r = client.post("/research", json={"question": "q?"})
    assert r.status_code == 502 and "secret" not in r.text


def test_stream_sends_steps_then_result(client):
    r = client.post("/research/stream", json={"question": "q?"})
    text = r.text
    assert "event: step" in text and "event: result" in text
    assert text.index("event: step") < text.index("event: result")


def test_rate_limit(monkeypatch, client):
    clock = [0.0]
    monkeypatch.setattr(api, "limiter", api.RateLimiter(limit=2, window=60, clock=lambda: clock[0]))
    codes = [client.post("/research", json={"question": "q?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    clock[0] = 61
    assert client.post("/research", json={"question": "q?"}).status_code == 200
