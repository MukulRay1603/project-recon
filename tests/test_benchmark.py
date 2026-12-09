"""Benchmark split, run loop, tuning and report. No network, no LLM."""
import json
import os

from eval import benchmark as bm

QUESTIONS = json.load(open(bm.QUESTIONS_F, encoding="utf-8"))


def test_split_is_stratified_deterministic_and_disjoint():
    s1, s2 = bm.make_split(QUESTIONS), bm.make_split(QUESTIONS)
    assert s1 == s2
    assert not set(s1["tune"]) & set(s1["test"])
    assert len(s1["tune"]) + len(s1["test"]) == 130
    tune_cats = [i[0] for i in s1["tune"]]
    assert (tune_cats.count("A"), tune_cats.count("B"), tune_cats.count("C")) == (20, 20, 12)


def test_committed_split_matches_seed():
    assert bm.load_json(bm.SPLITS_F) == bm.make_split(QUESTIONS)


def test_run_records_rows_resumes_and_survives_errors(tmp_path):
    qs = [{"id": "A1", "category": "A", "question": "qa"},
          {"id": "B1", "category": "B", "question": "boom"},
          {"id": "C1", "category": "C", "question": "qc"}]
    calls = []

    def runner(q):
        calls.append(q)
        if q == "boom":
            raise RuntimeError("rate limit")
        return {"verdict": "PASS", "first_pass_reliability": 0.6, "citations_total": 2,
                "citations_grounded": 1, "position": "p", "latency_ms": 1000}

    out = os.path.join(tmp_path, "run1.csv")
    bm.run_questions(qs, {}, out, runner=runner, judge=lambda *a: "MATCH")
    rows = bm.read_rows(out)
    assert len(calls) == 3 and [r["question_id"] for r in rows] == ["A1", "B1", "C1"]
    m = bm.run_metrics(rows)
    bm.run_questions(qs, {}, out, runner=runner, judge=lambda *a: "MATCH")  # resume: only the failed one
    assert calls[3:] == ["boom"] and len(bm.read_rows(out)) == 3
    assert rows[1]["error"].startswith("RuntimeError") and rows[0]["position_accuracy"] == "MATCH"
    assert m["error_rate"] == 1 / 3 and m["citations_grounded"] == 0.5 and m["catB_caught"] is None


def _row(cat, verdict, rel):
    return {"question_id": "x", "category": cat, "verdict": verdict, "first_pass_reliability": str(rel),
            "error": "", "citations_total": "0", "citations_grounded": "0", "latency_ms": "1000",
            "input_tokens": "10", "output_tokens": "5", "position_accuracy": "MATCH"}


def test_tune_picks_threshold_separating_a_from_b():
    rows = [_row("A", "PASS", r) for r in (0.62, 0.66, 0.70)] + \
           [_row("B", "PASS", r) for r in (0.40, 0.45, 0.52)]
    best, table = bm.tune_threshold(rows)
    assert 0.52 < best <= 0.62
    t, recall, fpr, _ = next(x for x in table if x[0] == best)
    assert recall == 1.0 and fpr == 0.0


def test_report_gives_mean_and_range():
    run1 = [_row("B", "STALE", 0.4), _row("B", "PASS", 0.6), _row("A", "PASS", 0.7)]
    run2 = [_row("B", "STALE", 0.4), _row("B", "STALE", 0.6), _row("A", "STALE", 0.7)]
    per_run = [bm.run_metrics(run1), bm.run_metrics(run2)]
    text = bm.format_report("t", per_run)
    assert "| Category B caught (STALE or CONTRADICTED) | 75.0% | 50.0% | 100.0% |" in text
    assert "| Category A wrongly flagged | 50.0% | 0.0% | 100.0% |" in text
    assert "—" not in text
