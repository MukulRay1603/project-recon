"""Live retrieval and reliability-scoring check. Needs network, no LLM key.

Runs the real retriever (Semantic Scholar, OpenAlex, DuckDuckGo) on fixed
sub-questions with an empty cache, then scores the papers with the LLM step
off, and prints timings. Used to measure retrieval changes.

    python scripts/live_checks/check_retrieval_live.py [--repeats 2]
"""
import argparse
import os
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SUB_QUESTIONS = [
    "What are the foundational methods for KV cache compression in transformers?",
    "What are the most effective KV cache compression techniques published recently?",
    "What are the open challenges in KV cache compression?",
]


def run_once():
    # Fresh cache dir per run so every request really goes to the network.
    os.environ["RECON_CACHE_DIR"] = tempfile.mkdtemp(prefix="recon-live-")
    import importlib

    from src import retriever_utils
    importlib.reload(retriever_utils)
    from src.agents import retriever
    importlib.reload(retriever)
    from src.reliability import score_papers

    t0 = time.perf_counter()
    state = retriever.retriever_node({"sub_questions": SUB_QUESTIONS, "decay_config": "linear"})
    t_retrieve = time.perf_counter() - t0
    papers = state["retrieved_papers"]

    t0 = time.perf_counter()
    scores = score_papers(papers, query="KV cache compression", use_llm=False)
    t_score = time.perf_counter() - t0
    with_doi = sum(1 for p in papers if p.doi)
    labels = {}
    for rs in scores.values():
        labels[rs.dominant_signal] = labels.get(rs.dominant_signal, 0) + 1
    return t_retrieve, t_score, len(papers), with_doi, len(state["web_results"]), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    print(f"S2 key set: {bool(os.getenv('S2_API_KEY'))}, OpenAlex key set: {bool(os.getenv('OPENALEX_API_KEY'))}")
    rows = []
    for i in range(args.repeats):
        r = run_once()
        rows.append(r)
        print(f"run {i + 1}: retrieve {r[0]:.1f} s, score {r[1]:.1f} s, papers {r[2]} "
              f"({r[3]} with DOI), web {r[4]}, labels {r[5]}")
    if len(rows) > 1:
        print(f"median retrieve {statistics.median(r[0] for r in rows):.1f} s, "
              f"median score {statistics.median(r[1] for r in rows):.1f} s")


if __name__ == "__main__":
    main()
