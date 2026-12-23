import logging
import threading
import time

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

from src.agents.counter_evidence import counter_evidence_node
from src.agents.critic import critic_node
from src.agents.planner import planner_node
from src.agents.retriever import retriever_node
from src.agents.synthesizer import synthesizer_node
from src.memory import init_db, load_session
from src.state import ResearchState, Verdict
from src.verify import verifier_node
from src.tracing import traced

load_dotenv()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Routing function — decides what happens after the critic
# ---------------------------------------------------------------------------

def route_after_critic(state: ResearchState) -> str:
    """
    Returns the name of the next node based on critic verdict.
    PASS / FORCED_PASS → synthesizer
    STALE / CONTRADICTED / INSUFFICIENT → retriever (retry loop)
    """
    verdict = state.get("critic_verdict", "")

    if verdict in (Verdict.PASS, Verdict.FORCED_PASS):
        logger.info(f"Routing: {verdict} → synthesizer")
        return "synthesizer"

    retry_count = state.get("retry_count", 0)
    if retry_count >= 2:
        logger.info("Routing: max retries → synthesizer (forced)")
        return "synthesizer"

    logger.info(f"Routing: {verdict} → retriever (retry {retry_count})")
    return "retriever"


def route_after_retriever_retry(state: ResearchState) -> str:
    """After a retry retrieval, always go to critic."""
    return "critic"


# ---------------------------------------------------------------------------
# Session loader — prepended to graph as first node
# ---------------------------------------------------------------------------

def session_loader_node(state: ResearchState) -> ResearchState:
    """
    Loads session context from SQLite before the planner runs.
    This gives the planner access to prior queries and positions.
    """
    session_id = state.get("session_id", "")
    if session_id:
        try:
            ctx = load_session(session_id)
            logger.info(
                f"Session loaded: {len(ctx.prior_positions)} prior positions"
            )
            return {**state, "session_context": ctx}
        except Exception as e:
            logger.warning(f"Session load failed: {e}")

    return state


# ---------------------------------------------------------------------------
# Retry retriever — uses rewritten questions from critic
# ---------------------------------------------------------------------------

def retry_retriever_node(state: ResearchState) -> ResearchState:
    """
    Like the retriever but uses rewritten_questions from the critic
    instead of sub_questions from the planner.
    Merges new results with existing ones.
    """
    rewritten = state.get("rewritten_questions") or []
    if not rewritten:
        logger.warning("Retry retriever: no rewritten questions, skipping")
        return state

    # Swap sub_questions for rewritten ones, run retriever
    retry_state = {**state, "sub_questions": rewritten, "_retry": True}
    result = retriever_node(retry_state)
    result.pop("_retry", None)  # internal flag, not part of the graph state

    # Merge new papers with existing (deduplicate by paper_id)
    existing_papers = state.get("retrieved_papers") or []
    new_papers = result.get("retrieved_papers") or []

    seen_ids = {p.paper_id for p in existing_papers if p.paper_id}
    seen_dois = {p.doi.lower() for p in existing_papers if p.doi}
    merged = list(existing_papers)
    for p in new_papers:
        doi = (p.doi or "").lower()
        if (p.paper_id and p.paper_id in seen_ids) or (doi and doi in seen_dois):
            continue
        merged.append(p)
        if p.paper_id:
            seen_ids.add(p.paper_id)
        if doi:
            seen_dois.add(doi)

    # Rank the merged set against the question again and keep the best.
    from src import relevance

    merged = relevance.rank(merged, state.get("original_query") or "", state.get("decay_config", "linear"))

    # Merge web results too
    existing_web = state.get("web_results") or []
    new_web = result.get("web_results") or []
    seen_urls = {r.url for r in existing_web}
    merged_web = list(existing_web)
    for r in new_web:
        if r.url not in seen_urls:
            merged_web.append(r)
            seen_urls.add(r.url)

    logger.info(
        f"Retry retriever: merged to {len(merged)} papers, "
        f"{len(merged_web)} web results"
    )

    return {
        **result,
        "retrieved_papers": merged,
        "web_results": merged_web,
        "sub_questions": state.get("sub_questions") or [],
    }


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """
    Build and compile the RECON LangGraph state machine.

    Flow:
    session_loader → planner → retriever → counter_evidence → critic
                                               ↓ PASS/FORCED_PASS
                                           synthesizer → END
                                               ↓ STALE/CONTRADICTED/INSUFFICIENT
                                       retry_retriever → critic (one extra search)
    """
    graph = StateGraph(ResearchState)

    # Add nodes
    graph.add_node("session_loader", traced("session_loader", session_loader_node))
    graph.add_node("planner", traced("planner", planner_node))
    graph.add_node("retriever", traced("retriever", retriever_node))
    graph.add_node("counter_evidence", traced("counter_evidence", counter_evidence_node))
    graph.add_node("critic", traced("critic", critic_node))
    graph.add_node("retry_retriever", traced("retry_retriever", retry_retriever_node))
    graph.add_node("synthesizer", traced("synthesizer", synthesizer_node))
    graph.add_node("verifier", traced("verifier", verifier_node))

    # Linear flow: session_loader → planner → retriever → critic
    graph.set_entry_point("session_loader")
    graph.add_edge("session_loader", "planner")
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "counter_evidence")
    graph.add_edge("counter_evidence", "critic")

    # Conditional routing after critic
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "synthesizer": "synthesizer",
            "retriever": "retry_retriever",
        }
    )

    # Retry loop: retry_retriever → critic
    graph.add_edge("retry_retriever", "critic")

    # The verifier checks the written answer against the papers' text, then ends.
    graph.add_edge("synthesizer", "verifier")
    graph.add_edge("verifier", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Public run function
# ---------------------------------------------------------------------------

def _initial_state(query: str, session_id: str, decay_config: str) -> ResearchState:
    return {
        "original_query": query,
        "session_id": session_id,
        "session_context": None,
        "sub_questions": [],
        "off_topic": False,
        "retrieved_papers": [],
        "citation_graph": {},
        "web_results": [],
        "opposing_papers": [],
        "critic_verdict": "",
        "critic_notes": "",
        "rewritten_questions": [],
        "retry_count": 0,
        "synthesized_position": "",
        "claim_confidences": [],
        "session_update": None,
        "export_md": "",
        "decay_config": decay_config,
        "calibration_bin": "",
        "latency_ms": 0.0,
        "paper_reliability_scores": {},
        "citation_check": {},
        "trace": [],
        "reliability_history": [],
        "answer_failed": False,
        "support_check": [],
        "citation_stance": {},
    }


_compiled = None
_compiled_lock = threading.Lock()


def get_graph():
    """Compile the graph once per process; compiling on every request was wasted work."""
    global _compiled
    with _compiled_lock:
        if _compiled is None:
            _compiled = build_graph()
    return _compiled


def stream_recon(query: str, session_id: str, decay_config: str = "linear"):
    """
    Same pipeline as run_recon, but yields (node_name, state_so_far) after
    each node finishes, so a UI can show progress per agent. The last item
    is ("__done__", final_state) with latency_ms filled in.
    """
    init_db()
    graph = get_graph()
    state = dict(_initial_state(query, session_id, decay_config))
    start = time.time()
    for update in graph.stream(state, stream_mode="updates"):
        for node, delta in update.items():
            if delta:
                state.update(delta)
            yield node, state
    state["latency_ms"] = (time.time() - start) * 1000
    yield "__done__", state


def run_recon(
    query: str,
    session_id: str,
    decay_config: str = "linear",
) -> ResearchState:
    """
    Run the full RECON pipeline for a query.
    Returns the final state.
    """
    init_db()

    graph = get_graph()

    initial_state = _initial_state(query, session_id, decay_config)

    start = time.time()
    logger.info(f"RECON run started: '{query[:60]}'")

    final_state = graph.invoke(initial_state)

    elapsed_ms = (time.time() - start) * 1000
    final_state["latency_ms"] = elapsed_ms
    logger.info(f"RECON run complete in {elapsed_ms:.0f}ms")

    return final_state