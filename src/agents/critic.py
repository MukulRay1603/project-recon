import logging
import os
from datetime import datetime
from dotenv import load_dotenv
from src.llm_config import get_chat_model
from langchain_core.messages import SystemMessage, HumanMessage

from src.llm_parsing import ContradictionVerdict, invoke_parsed, parse_object, parse_string_array
from src.state import ResearchState, Paper, Verdict
from src.reliability import score_papers
from src.prompt_safety import DATA_RULE, data

load_dotenv()
logger = logging.getLogger(__name__)

CURRENT_YEAR = datetime.now().year
_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = get_chat_model(temperature=0.1)
    return _llm


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

CONTRADICTION_SYSTEM = """You are evaluating whether two ML research papers contradict each other.

Given two paper abstracts, determine if paper B explicitly refutes, supersedes, or contradicts the main claims of paper A.

Output ONLY a JSON object:
{"contradicts": true/false, "reason": "one sentence explanation"}

Be strict — only mark contradicts=true if there is a clear, explicit disagreement on a specific technical claim.
Do not mark contradicts=true just because papers propose different methods.
""" + DATA_RULE

REWRITE_SYSTEM = """You are rewriting research sub-questions to improve search results.

Given the original sub-questions and a rewrite strategy, output ONLY a JSON array of 2 new questions.
Make questions shorter and more keyword-focused for academic search.
Format: ["question 1", "question 2"]
No preamble.
""" + DATA_RULE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _invoke_text(messages) -> str:
    return get_llm().invoke(messages).content.strip()


def _mean_age_months(papers: list[Paper]) -> float:
    """Returns mean age of papers in months."""
    ages = [(CURRENT_YEAR - p.year) * 12 for p in papers if p.year and p.year > 0]
    return sum(ages) / len(ages) if ages else 9999.0


def _check_contradiction(paper_a: Paper, paper_b: Paper) -> tuple[bool, str]:
    """Ask the LLM whether paper_b contradicts paper_a."""
    if not paper_a.abstract or not paper_b.abstract:
        return False, "Missing abstract"

    prompt = f"""Paper A ({paper_a.year}): {data(paper_a.title, 300)}
Abstract: {data(paper_a.abstract, 400)}

Paper B ({paper_b.year}): {data(paper_b.title, 300)}
Abstract: {data(paper_b.abstract, 400)}

Does paper B explicitly contradict or supersede paper A?"""

    try:
        verdict = invoke_parsed(
            _invoke_text,
            [SystemMessage(content=CONTRADICTION_SYSTEM), HumanMessage(content=prompt)],
            lambda raw: parse_object(raw, ContradictionVerdict),
            schema="ContradictionVerdict",
        )
        if verdict:
            return verdict.contradicts, verdict.reason
    except Exception as e:
        logger.warning(f"Contradiction check failed: {e}")

    return False, ""


PAIR_WORKERS = 6  # pair checks are independent LLM calls; run them at once


def _check_pairs(pairs: list[tuple[Paper, Paper]]) -> list[tuple[str, str, str]]:
    """Run _check_contradiction on each (older, newer) pair concurrently;
    results keep the pair order."""
    if not pairs:
        return []
    from src.tracing import Pool as ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(PAIR_WORKERS, len(pairs))) as pool:
        verdicts = list(pool.map(lambda ab: _check_contradiction(*ab), pairs))
    found = []
    for (a, b), (contradicts, reason) in zip(pairs, verdicts):
        if contradicts:
            found.append((a.title, b.title, reason))
            logger.info(f"Contradiction: '{a.title[:40]}' vs '{b.title[:40]}'")
    return found


def _detect_contradictions(papers: list[Paper]) -> list[tuple[str, str, str]]:
    """Check top 4 papers for contradictions. Only checks pairs with 2+ year gap."""
    pairs = []
    top_papers = papers[:4]
    for i, pa in enumerate(top_papers):
        for pb in top_papers[i+1:]:
            if abs((pa.year or 0) - (pb.year or 0)) < 2:
                continue
            older = pa if (pa.year or 0) < (pb.year or 0) else pb
            newer = pa if (pa.year or 0) > (pb.year or 0) else pb
            pairs.append((older, newer))
    return _check_pairs(pairs)


# STALE fires when the mean edge-reliability score of the retrieved papers is
# below this value. It was tuned on the same 130-question benchmark it is
# reported on (0.40 -> 0.50), so treat benchmark recall as optimistic.
STALE_RELIABILITY_THRESHOLD = 0.50


def stale_threshold() -> float:
    """RECON_STALE_THRESHOLD overrides the default (used by eval/benchmark.py tune)."""
    try:
        return float(os.environ.get("RECON_STALE_THRESHOLD", STALE_RELIABILITY_THRESHOLD))
    except ValueError:
        return STALE_RELIABILITY_THRESHOLD
# Used only when reliability scoring fails entirely (v1 behaviour).
STALE_AGE_MONTHS_FALLBACK = 24


# How many supporting / opposing papers to pair in the counter-evidence check.
# 2 x 2 = at most 4 extra LLM calls per critic pass.
COUNTER_TOP_SUPPORTING = 2
COUNTER_TOP_OPPOSING = 2


def _detect_counter_contradictions(
    papers: list[Paper], opposing: list[Paper]
) -> list[tuple[str, str, str]]:
    """Pair the top supporting papers with the top papers from the
    counter-evidence search. Unlike _detect_contradictions there is no 2-year
    gap requirement: a critique can appear the same year as the paper it
    critiques. We only require the opposing paper not to be *older*, since
    the question asked of the LLM is "does B refute or supersede A?"."""
    pairs = []
    for supporting in papers[:COUNTER_TOP_SUPPORTING]:
        for opp in opposing[:COUNTER_TOP_OPPOSING]:
            if (opp.year or 0) < (supporting.year or 0):
                continue
            if opp.paper_id and opp.paper_id == supporting.paper_id:
                continue
            pairs.append((supporting, opp))
    return _check_pairs(pairs)


def _rewrite_questions(sub_questions: list[str], strategy: str) -> list[str]:
    """Rewrite sub-questions using LLM based on strategy."""
    if not sub_questions:
        return []

    strategy_instructions = {
        "broaden": "Broaden the questions to retrieve more papers. Use more general terms.",
        "recent": "Rewrite to focus on very recent work (2023-2025). Add 'recent', 'latest', '2024' keywords.",
        "probe_contradiction": "Rewrite to explore the specific disagreement. Focus on the contested claim.",
    }

    instruction = strategy_instructions.get(strategy, strategy_instructions["broaden"])
    questions_text = "\n".join(f"{i+1}. {data(q, 300)}" for i, q in enumerate(sub_questions[:2]))

    prompt = f"""Strategy: {instruction}

Original questions:
{questions_text}

Output 2 improved search queries as a JSON array."""

    try:
        questions = invoke_parsed(
            _invoke_text,
            [SystemMessage(content=REWRITE_SYSTEM), HumanMessage(content=prompt)],
            parse_string_array,
            schema="StringArray",
        )
        if questions:
            return questions[:2]
    except Exception as e:
        logger.warning(f"Question rewrite failed: {e}")

    return sub_questions[:2]


# ---------------------------------------------------------------------------
# Critic node
# ---------------------------------------------------------------------------

def critic_node(state: ResearchState) -> ResearchState:
    """
    Reads:  retrieved_papers, retry_count, sub_questions
    Writes: critic_verdict, critic_notes, rewritten_questions,
            retry_count, calibration_bin
    """
    papers = state.get("retrieved_papers") or []
    retry_count = state.get("retry_count", 0)

    # FORCED PASS — max retries reached
    if retry_count >= 2:
        logger.info("Critic: max retries reached, forcing PASS")
        return {
            "critic_verdict": Verdict.FORCED_PASS,
            "critic_notes": "Max retries reached. Passing with available evidence.",
            "rewritten_questions": [],
            "retry_count": retry_count,
            "calibration_bin": Verdict.FORCED_PASS,
            "paper_reliability_scores": {},
        }

    # INSUFFICIENT — not enough papers
    if len(papers) < 3:
        logger.info(f"Critic: insufficient papers ({len(papers)})")
        rewritten = _rewrite_questions(state.get("sub_questions") or [], "broaden")
        return {
            "critic_verdict": Verdict.INSUFFICIENT,
            "critic_notes": f"Only {len(papers)} papers retrieved. Need at least 3.",
            "rewritten_questions": rewritten,
            "retry_count": retry_count + 1,
            "calibration_bin": Verdict.INSUFFICIENT,
            "paper_reliability_scores": {},
            "reliability_history": list(state.get("reliability_history") or []) + [None],
        }

    # INSUFFICIENT — scores too low
    high_score_papers = [p for p in papers if p.hybrid_score >= 0.40]
    if len(high_score_papers) < 3:
        logger.info("Critic: insufficient high-score papers")
        rewritten = _rewrite_questions(state.get("sub_questions") or [], "broaden")
        return {
            "critic_verdict": Verdict.INSUFFICIENT,
            "critic_notes": "Fewer than 3 papers with hybrid_score >= 0.40.",
            "rewritten_questions": rewritten,
            "retry_count": retry_count + 1,
            "calibration_bin": Verdict.INSUFFICIENT,
            "paper_reliability_scores": {},
            "reliability_history": list(state.get("reliability_history") or []) + [None],
        }

    # --- Phase 2.4: Compute edge reliability scores for all papers ---
    original_query = state.get("original_query", "")
    try:
        reliability_scores = score_papers(papers, query=original_query, use_llm=True)
        if not reliability_scores:
            logger.warning("score_papers() returned empty dict — falling back to no reliability scores")
    except Exception as e:
        logger.warning(f"score_papers() failed entirely: {e} — trust summary will be skipped")
        reliability_scores = {}

    # --- Run STALE and CONTRADICTED checks in parallel (both always run) ---
    mean_age = _mean_age_months(papers)
    # v2: STALE = low reliability across retrieved papers (not just mean age)
    if reliability_scores:
        mean_reliability = sum(rs.score for rs in reliability_scores.values()) / len(reliability_scores)
        is_stale = mean_reliability < stale_threshold()
        stale_reason = (f"mean reliability {mean_reliability:.2f} < {stale_threshold():.2f} "
                        f"threshold, mean age {mean_age:.0f} months")
    else:
        mean_reliability = None
        # fallback to v1 age threshold if scorer failed
        is_stale = mean_age > STALE_AGE_MONTHS_FALLBACK
        stale_reason = (f"reliability scores unavailable; mean age {mean_age:.0f} months > "
                        f"{STALE_AGE_MONTHS_FALLBACK} month fallback threshold")

    # Mean reliability of each critic pass, so the threshold can be tuned
    # offline on recorded runs (eval/benchmark.py tune).
    history = list(state.get("reliability_history") or []) + [
        round(mean_reliability, 4) if mean_reliability is not None else None]

    contradictions = _detect_contradictions(papers)
    # v2.1: also check against papers found by the counter-evidence search.
    # Same LLM check, same verdict rule; only the candidate pairs are new.
    opposing = state.get("opposing_papers") or []
    if opposing:
        already = {(c[0], c[1]) for c in contradictions}
        for c in _detect_counter_contradictions(papers, opposing):
            if (c[0], c[1]) not in already:
                contradictions.append(c)
    is_contradicted = len(contradictions) > 0

    # --- Combine signals: CONTRADICTED wins when both fire ---
    if is_contradicted and is_stale:
        verdict = Verdict.CONTRADICTED
        contradiction_details = "; ".join(f"'{c[0]}' vs '{c[1]}': {c[2]}" for c in contradictions)
        notes = f"CONTRADICTED (also stale: {stale_reason}). Contradictions found: {contradiction_details}"
        strategy = "probe_contradiction"
    elif is_contradicted:
        verdict = Verdict.CONTRADICTED
        contradiction_details = "; ".join(f"'{c[0]}' vs '{c[1]}': {c[2]}" for c in contradictions)
        notes = f"Contradictions found: {contradiction_details}"
        strategy = "probe_contradiction"
    elif is_stale:
        verdict = Verdict.STALE
        notes = f"Evidence is stale ({stale_reason})"
        strategy = "recent"
    else:
        # PASS — all checks clear
        return {
            "critic_verdict": Verdict.PASS,
            "critic_notes": f"Evidence passes all checks (mean age {mean_age:.0f} months, {len(papers)} papers, no contradictions detected)",
            "retry_count": retry_count,
            "rewritten_questions": [],
            "calibration_bin": Verdict.PASS,
            "paper_reliability_scores": {pid: rs.__dict__ for pid, rs in reliability_scores.items()},
            "reliability_history": history,
        }

    # --- Non-PASS path: rewrite questions and return ---
    sub_questions = state.get("sub_questions") or []
    rewritten = _rewrite_questions(sub_questions, strategy)
    return {
        "critic_verdict": verdict,
        "critic_notes": notes,
        "rewritten_questions": rewritten,
        "retry_count": retry_count + 1,
        "calibration_bin": verdict,
        "paper_reliability_scores": {pid: rs.__dict__ for pid, rs in reliability_scores.items()},
        "reliability_history": history,
    }