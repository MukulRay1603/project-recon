"""End-to-end wiring check with live retrieval and a scripted stand-in LLM.

Runs the real LangGraph pipeline (session loader, planner, retriever,
counter-evidence, critic, synthesizer) against the live paper APIs, but
replaces the LLM with a stub that returns well-formed replies. It proves the
pieces fit together (state flow, retries, citation check, trace, SQLite)
without an LLM key. It says nothing about answer quality.

    python scripts/live_checks/check_pipeline_stub_llm.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("RECON_CACHE_DIR", tempfile.mkdtemp(prefix="recon-stub-"))
os.environ["SESSION_DB_PATH"] = os.path.join(tempfile.mkdtemp(prefix="recon-db-"), "sessions.db")

from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, LLMResult  # noqa: E402

from src.tracing import USAGE_CALLBACK  # noqa: E402

STATE = {"papers": []}


class StubLLM:
    """Answers by recognising which agent's system prompt it was given."""

    def invoke(self, messages):
        system = messages[0].content
        if "Planner agent" in system:
            text = ("1. What are the foundational methods for KV cache compression in transformers?\n"
                    "2. What KV cache compression techniques were published recently?\n"
                    "3. What are the open problems in KV cache compression?")
        elif "contradict each other" in system:
            text = '{"contradicts": false, "reason": "stub"}'
        elif "content_coherence" in system:
            n = messages[1].content.count("Paper ")
            text = "[" + ",".join(f'{{"paper_index": {i}, "coherence": 0.8}}' for i in range(1, n + 1)) + "]"
        elif "rewriting research sub-questions" in system:
            text = '["kv cache compression survey", "kv cache quantization"]'
        elif "Synthesizer agent" in system:
            p = STATE["papers"][0] if STATE["papers"] else None
            real = f"[{p.authors[0].split()[-1]} et al., {p.year}]" if p and p.authors else "[1]"
            text = (f"## Overview\nKV caches grow with context {real}.\n\n## Key Findings\n"
                    f"- **Made up**: invented claim [Nobody et al., 2001]\n\n## Active Debates\nNone.\n\n"
                    f"## Outlook\nMore work needed.")
        elif "extracting individual claims" in system:
            text = '[{"text": "KV caches grow with context", "source_title": "x", "source_year": 2024, "confidence": "high"}]'
        else:
            text = "[]"
        USAGE_CALLBACK.on_llm_end(LLMResult(generations=[[ChatGeneration(message=AIMessage(
            content=text, usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}))]]))

        class R:
            content = text
        return R()


def main():
    from src import reliability
    from src.agents import critic, planner, synthesizer
    from src.graph import run_recon

    stub = StubLLM()
    for mod in (critic, planner, synthesizer):
        mod.get_llm = lambda: stub
    reliability.get_chat_model = lambda **k: stub
    original = synthesizer._format_evidence

    def capture(papers, web):
        STATE["papers"] = papers
        return original(papers, web)
    synthesizer._format_evidence = capture

    state = run_recon("What is the state of KV cache compression for long-context LLMs?", "stub-session")
    print(f"verdict: {state['critic_verdict']}  retries: {state['retry_count']}  "
          f"papers: {len(state['retrieved_papers'])}  counter-evidence: {len(state.get('opposing_papers') or [])}")
    print(f"reliability per critic pass: {state.get('reliability_history')}")
    print(f"citation check: {state.get('citation_check')}")
    print("trace:")
    for e in state.get("trace") or []:
        print(f"  {e['node']:<17} {e['ms'] / 1000:6.1f} s  llm_calls={e['llm_calls']}  tokens={e['input_tokens']}/{e['output_tokens']}")
    print(f"total latency: {state['latency_ms'] / 1000:.1f} s")
    assert state["synthesized_position"] and "Citation check" in state["synthesized_position"]
    print("OK: pipeline ran end to end with live retrieval and a stub LLM")


if __name__ == "__main__":
    main()
