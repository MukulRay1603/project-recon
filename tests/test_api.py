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
    monkeypatch.setattr(api, "budget", api.DailyBudget(1000))
    monkeypatch.setattr(api, "client_daily", api.ClientDailyLimit(1000))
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


def test_web_page_and_assets_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<title>RECON" in r.text
    assert client.get("/static/fonts/recon-text.woff2").headers["content-type"] == "font/woff2"
    for asset in ("static/app.js", "static/style.css"):
        assert client.get("/" + asset).status_code == 200


def test_stream_step_reports_next_node(client):
    import json as _json
    text = client.post("/research/stream", json={"question": "q?"}).text
    step = next(b for b in text.split("\n\n") if b.startswith("event: step"))
    payload = _json.loads(step.split("data: ", 1)[1])
    assert payload["node"] == "planner" and payload["next"] == "retriever"


def test_next_step_routing():
    assert api.next_step("critic", {"critic_verdict": "STALE", "retry_count": 1}) == "retry_retriever"
    assert api.next_step("critic", {"critic_verdict": "STALE", "retry_count": 2}) == "synthesizer"
    assert api.next_step("retry_retriever", {}) == "critic"
    assert api.next_step("synthesizer", {}) == "verifier"
    assert api.next_step("verifier", {}) is None


def test_client_key_uses_proxy_hop_not_client_header(monkeypatch):
    from starlette.requests import Request

    req = Request({"type": "http", "client": ("10.0.0.1", 1), "headers": [
        (b"x-forwarded-for", b"6.6.6.6, 203.0.113.7")]})
    assert api.client_key(req) == "10.0.0.1"
    monkeypatch.setenv("RECON_TRUST_PROXY", "1")
    assert api.client_key(req) == "203.0.113.7"


def test_daily_budget_blocks_then_resets_next_day(monkeypatch, client):
    day = ["2026-12-09"]
    monkeypatch.setattr(api, "budget", api.DailyBudget(2, today=lambda: day[0]))
    codes = [client.post("/research", json={"question": "q"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert client.get("/health").json()["daily_remaining"] == 0
    day[0] = "2026-12-10"
    assert client.post("/research", json={"question": "q"}).status_code == 200


def test_invalid_input_does_not_use_budget(monkeypatch, client):
    monkeypatch.setattr(api, "budget", api.DailyBudget(1))
    assert client.post("/research", json={"question": "   "}).status_code == 400
    assert api.budget.remaining() == 1


def test_busy_server_answers_503_and_frees_slots(monkeypatch, client):
    import threading
    monkeypatch.setattr(api, "_slots", threading.BoundedSemaphore(1))
    held = api.RunSlot()
    r = client.post("/research/stream", json={"question": "q"})
    assert r.status_code == 503 and r.headers["retry-after"] == "60"
    assert api.budget.remaining() == 1000  # a busy reply costs no budget
    held.release()
    held.release()  # releasing twice is harmless
    assert client.post("/research/stream", json={"question": "q"}).status_code == 200
    assert client.post("/research", json={"question": "q"}).status_code == 200  # slot came back


def test_dropped_slot_is_released_on_garbage_collection(monkeypatch):
    import gc
    import threading
    monkeypatch.setattr(api, "_slots", threading.BoundedSemaphore(1))
    api.RunSlot()  # never released explicitly
    gc.collect()
    api.RunSlot().release()


def test_papers_carry_reader_fields(client):
    paper = client.post("/research", json={"question": "q"}).json()["papers"][0]
    assert paper["abstract"] == "a"
    assert paper["links"]["doi"] == "https://doi.org/10.1/x"
    assert paper["links"]["scholar"].startswith("https://scholar.google.com/scholar?q=")


def test_paper_links_only_from_known_ids():
    from src.state import Paper
    oa = Paper(title="T", abstract="", year=2020, citation_count=0,
               paper_id="openalex:https://openalex.org/W123", source="openalex")
    s2 = Paper(title="T", abstract="", year=2020, citation_count=0, paper_id="abc123", source="semantic_scholar")
    assert api.paper_links(oa)["openalex"] == "https://openalex.org/W123" and "doi" not in api.paper_links(oa)
    assert api.paper_links(s2)["semantic_scholar"] == "https://www.semanticscholar.org/paper/abc123"


def test_web_result_drops_non_http_urls():
    from src.state import WebResult
    assert api._web(WebResult(url="javascript:alert(1)", snippet="", title="x"))["url"] == ""


def test_busy_reply_costs_no_rate_token(monkeypatch, client):
    import threading
    monkeypatch.setattr(api, "_slots", threading.BoundedSemaphore(1))
    monkeypatch.setattr(api, "limiter", api.RateLimiter(limit=1))
    held = api.RunSlot()
    assert client.post("/research", json={"question": "q"}).status_code == 503
    held.release()
    assert client.post("/research", json={"question": "q"}).status_code == 200


def test_client_ip_header_when_configured(monkeypatch):
    from starlette.requests import Request
    monkeypatch.setenv("RECON_CLIENT_IP_HEADER", "True-Client-IP")
    req = Request({"type": "http", "headers": [(b"true-client-ip", b"203.0.113.9")], "client": ("10.0.0.1", 1)})
    assert api.client_key(req) == "203.0.113.9"


def test_page_files_revalidate_and_fonts_cache(client):
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"
    assert "immutable" in client.get("/static/fonts/recon-display.woff2").headers["cache-control"]


def test_pdf_link_only_for_http_urls():
    from src.state import Paper
    ok = Paper(title="T", abstract="", year=2020, citation_count=0, paper_id="x", pdf_url="https://arxiv.org/pdf/1")
    bad = Paper(title="T", abstract="", year=2020, citation_count=0, paper_id="x", pdf_url="javascript:alert(1)")
    assert api.paper_links(ok)["pdf"] == "https://arxiv.org/pdf/1" and "pdf" not in api.paper_links(bad)


def _stream_with_verifier(**kwargs):
    p = Paper(title="P", abstract="a", year=2024, citation_count=3, paper_id="p1", doi="10.1/x")
    state = {"session_id": kwargs["session_id"], "trace": [{"node": "synthesizer", "ms": 1.0}],
             "critic_verdict": "PASS", "synthesized_position": "answer [1]", "retrieved_papers": [p]}
    yield "synthesizer", dict(state)
    state.update(support_check=[{"sentence": "s", "paper": 0, "verdict": "SUPPORTED", "source": "abstract"}],
                 citation_stance={"0": {"supporting": 1}}, latency_ms=50.0)
    yield "verifier", dict(state)
    yield "__done__", state


def test_stream_sends_answer_before_checks(client, monkeypatch):
    import json as _json
    monkeypatch.setattr(api.verify, "enabled", lambda: True)
    api.app.dependency_overrides[api._stream_fn] = lambda: _stream_with_verifier
    text = client.post("/research/stream", json={"question": "q?"}).text
    blocks = [b for b in text.split("\n\n") if b.startswith("event: ")]
    kinds = [b.split("\n")[0][7:] for b in blocks]
    assert kinds == ["step", "result", "step", "checks"]
    early = _json.loads(blocks[1].split("data: ", 1)[1])
    assert early["checks_pending"] is True and early["answer"] == "answer [1]" and early["support"] == []
    checks = _json.loads(blocks[3].split("data: ", 1)[1])
    assert checks["support_summary"]["supported"] == 1 and checks["stance"] == {"0": {"supporting": 1}}


def test_stream_without_verifier_sends_one_result(client, monkeypatch):
    monkeypatch.setattr(api.verify, "enabled", lambda: False)
    api.app.dependency_overrides[api._stream_fn] = lambda: _stream_with_verifier
    text = client.post("/research/stream", json={"question": "q?"}).text
    assert text.count("event: result") == 1 and "event: checks" not in text


def test_failed_answer_is_flagged_not_saved(monkeypatch):
    from src.agents import synthesizer

    class Down:
        def invoke(self, msgs):
            raise RuntimeError("quota")
    saved = []
    monkeypatch.setattr(synthesizer, "get_llm", lambda: Down())
    monkeypatch.setattr(synthesizer, "save_turn", lambda *a: saved.append(a))
    monkeypatch.setattr(synthesizer, "log_verdict", lambda **k: None)
    out = synthesizer.synthesizer_node({"original_query": "q", "session_id": "s", "critic_verdict": "PASS"})
    assert out["answer_failed"] and not saved
    assert api.result_json(out)["answer_failed"] is True


def test_retries_counts_repeated_searches():
    trace = [{"node": n} for n in ("retriever", "critic", "retry_retriever", "critic")]
    assert api.result_json({"retry_count": 2, "trace": trace})["retries"] == 1


def test_counter_evidence_keeps_its_source_link():
    p = Paper(title="T", abstract="", year=2020, citation_count=0, paper_id="abc", source="semantic_scholar+counter")
    j = api._paper(p, {})
    assert j["source"] == "semantic_scholar" and "semantic_scholar" in j["links"]


def test_one_client_cannot_use_the_whole_day():
    day = ["mon"]
    lim = api.ClientDailyLimit(2, today=lambda: day[0])
    assert [lim.take("a"), lim.take("a"), lim.take("a"), lim.take("b")] == [True, True, False, True]
    day[0] = "tue"
    assert lim.take("a")


def test_logged_addresses_are_masked():
    assert api.masked("203.0.113.7") == "203.0.x.x"
    assert api.masked("2001:db8:1::7") == "2001:db8::x"


def test_planner_flags_off_topic_questions(monkeypatch):
    from types import SimpleNamespace

    from src.agents import planner
    reply = "OFF_TOPIC\n1. What rice cooking methods are recommended?\n2. What are recent studies on rice texture?"
    monkeypatch.setattr(planner, "get_llm", lambda: SimpleNamespace(invoke=lambda m: SimpleNamespace(content=reply)))
    out = planner.planner_node({"original_query": "How do I cook rice?"})
    assert out["off_topic"] and len(out["sub_questions"]) == 2
    assert api.result_json(out)["off_topic"] is True


def test_client_is_counted_from_the_end_of_the_proxy_chain(monkeypatch):
    from types import SimpleNamespace

    def key(chain):
        return api.client_key(SimpleNamespace(headers={"x-forwarded-for": chain}, client=SimpleNamespace(host="10.0.0.1")))
    monkeypatch.delenv("RECON_CLIENT_IP_HEADER", raising=False)
    monkeypatch.setenv("RECON_TRUST_PROXY", "3")
    assert key("203.0.113.7, 172.71.0.1, 10.28.0.1") == "203.0.113.7"
    assert key("1.2.3.4, 203.0.113.7, 172.71.0.1, 10.28.0.1") == "203.0.113.7"  # a forged first entry is ignored
    monkeypatch.setenv("RECON_TRUST_PROXY", "0")
    assert key("1.2.3.4") == "10.0.0.1"


def test_front_page_quotes_the_saved_example():
    """The marked-up sentences on the front page must be what the saved run really said."""
    import html
    import json
    import re
    from pathlib import Path

    web = Path(__file__).resolve().parent.parent / "web"
    page = html.unescape((web / "index.html").read_text(encoding="utf-8"))
    support = json.loads((web / "example.json").read_text(encoding="utf-8"))["result"]["support"]
    verdicts = {"good": "SUPPORTED", "warn": "PARTIAL", "bad": "NOT_SUPPORTED"}
    marks = re.findall(r'<mark class="hl (\w+)">(.*?)</mark>', page)
    assert len(marks) == 3
    for tone, text in marks:
        parts = [t.strip() for t in text.split("\u2026") if t.strip()]
        assert any(r["verdict"] == verdicts[tone] and all(t in r["sentence"] for t in parts) for r in support), text
