"""RECON benchmark: fixed split, offline threshold tuning, repeated runs, report.

The earlier numbers came from single runs, and the STALE threshold was tuned
on the same questions it was reported on. This script fixes both:

  1. split   Stratified, seeded split of the 130 questions into a tuning set
             (40 percent of each category) and a held-out test set. Written
             to eval/splits.json; the same seed always gives the same split.
  2. run     Runs the current pipeline on one split, N times, one CSV per run
             under eval/results/<name>/. Resumable: finished questions are
             skipped on restart.
  3. tune    Picks the STALE threshold from the tuning runs only, offline,
             from each question's first-pass mean reliability.
  4. report  Mean and range over runs for every metric; writes REPORT.md.

Typical use (needs an LLM key; see README):

    python eval/benchmark.py split
    python eval/benchmark.py run --split tune --name tune-v3 --repeats 1
    python eval/benchmark.py tune --name tune-v3
    RECON_STALE_THRESHOLD=<chosen> python eval/benchmark.py run --split test --name test-v3 --repeats 3
    python eval/benchmark.py report --name test-v3
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import time
import uuid

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(EVAL_DIR))

QUESTIONS_F = os.path.join(EVAL_DIR, "questions.json")
GT_F = os.path.join(EVAL_DIR, "ground_truth.json")
SPLITS_F = os.path.join(EVAL_DIR, "splits.json")
RESULTS_DIR = os.path.join(EVAL_DIR, "results")

TUNE_FRACTION = 0.4
SEED = "recon-2026-12"
FLAG_VERDICTS = ("STALE", "CONTRADICTED")

COLUMNS = ["question_id", "category", "verdict", "retry_count", "first_pass_reliability",
           "latency_ms", "papers", "citations_total", "citations_grounded", "llm_calls",
           "input_tokens", "output_tokens", "position_accuracy", "error"]


# --- split -------------------------------------------------------------------

def make_split(questions: list[dict], fraction: float = TUNE_FRACTION, seed: str = SEED) -> dict:
    """Stratified by category; order within a category comes from a seeded hash."""
    by_cat: dict[str, list[str]] = {}
    for q in questions:
        by_cat.setdefault(q["category"], []).append(q["id"])
    tune, test = [], []
    for cat in sorted(by_cat):
        ids = sorted(by_cat[cat], key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
        k = round(len(ids) * fraction)
        tune += sorted(ids[:k])
        test += sorted(ids[k:])
    return {"seed": seed, "tune_fraction": fraction, "tune": tune, "test": test}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --- run -----------------------------------------------------------------------

def _ground_truth(entry: dict) -> str:
    return str(entry.get("ground_truth") or entry.get("supersession") or entry.get("camps") or "")


def recon_runner(question: str) -> dict:
    """Run the real pipeline once and return the fields the benchmark records."""
    from src.graph import run_recon
    from src.tracing import summarize

    state = run_recon(question, session_id=str(uuid.uuid4()), decay_config="linear")
    hist = state.get("reliability_history") or []
    cites = state.get("citation_check") or {}
    totals = summarize(state.get("trace") or [])
    return {
        "verdict": state.get("critic_verdict", ""),
        "retry_count": state.get("retry_count", 0),
        "first_pass_reliability": hist[0] if hist and hist[0] is not None else "",
        "latency_ms": round(state.get("latency_ms", 0.0), 1),
        "papers": len(state.get("retrieved_papers") or []),
        "citations_total": cites.get("total", 0),
        "citations_grounded": cites.get("grounded", 0),
        "llm_calls": totals["llm_calls"],
        "input_tokens": totals["input_tokens"],
        "output_tokens": totals["output_tokens"],
        "position": state.get("synthesized_position", ""),
    }


def default_judge(question: str, ground_truth: str, position: str, category: str) -> str:
    from eval.run_eval import llm_judge

    return llm_judge(question, ground_truth, position, category)[0]


def _done_ids(path: str) -> set[str]:
    """Ids already finished. Rows that ended in an error are removed from the
    file so a restart runs those questions again."""
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    good = [r for r in rows if not r.get("error")]
    if len(good) != len(rows):
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(good)
    return {r["question_id"] for r in good}


def run_questions(questions: list[dict], gt: dict, out_path: str, runner=recon_runner,
                  judge=default_judge, pause_s: float = 0.0) -> None:
    """Run each question once and append one row per question to out_path."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = _done_ids(out_path)
    new_file = not os.path.exists(out_path)
    with open(out_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        todo = [q for q in questions if q["id"] not in done]
        for i, q in enumerate(todo, 1):
            row = {c: "" for c in COLUMNS}
            row.update(question_id=q["id"], category=q["category"])
            try:
                out = runner(q["question"])
                row.update({k: v for k, v in out.items() if k in COLUMNS})
                row["position_accuracy"] = judge(q["question"], _ground_truth(gt.get(q["id"], {})),
                                                 out.get("position", ""), q["category"])
            except Exception as e:  # record and continue; the report shows the error rate
                row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            writer.writerow(row)
            f.flush()
            print(f"  [{i}/{len(todo)}] {q['id']} {row['verdict'] or row['error'][:40]}")
            if pause_s:
                time.sleep(pause_s)


# --- metrics -----------------------------------------------------------------------

def read_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _rate(rows, pred) -> float | None:
    return sum(1 for r in rows if pred(r)) / len(rows) if rows else None


def run_metrics(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error")]
    cat = {c: [r for r in ok if r["category"] == c] for c in "ABC"}
    cites_total = sum(int(r["citations_total"] or 0) for r in ok)
    cites_good = sum(int(r["citations_grounded"] or 0) for r in ok)
    lat = [float(r["latency_ms"]) for r in ok if r.get("latency_ms")]
    toks = [int(r["input_tokens"] or 0) + int(r["output_tokens"] or 0) for r in ok]
    return {
        "questions": len(rows),
        "error_rate": _rate(rows, lambda r: bool(r.get("error"))),
        "catB_caught": _rate(cat["B"], lambda r: r["verdict"] in FLAG_VERDICTS),
        "catB_via_stale": _rate(cat["B"], lambda r: r["verdict"] == "STALE"),
        "catA_flagged": _rate(cat["A"], lambda r: r["verdict"] in FLAG_VERDICTS),
        "catC_contradicted": _rate(cat["C"], lambda r: r["verdict"] == "CONTRADICTED"),
        "position_match": _rate(ok, lambda r: r.get("position_accuracy") == "MATCH"),
        "citations_grounded": cites_good / cites_total if cites_total else None,
        "mean_latency_s": statistics.mean(lat) / 1000 if lat else None,
        "mean_tokens": statistics.mean(toks) if toks else None,
    }


LABELS = {
    "catB_caught": "Category B caught (STALE or CONTRADICTED)",
    "catB_via_stale": "Category B caught by STALE",
    "catA_flagged": "Category A wrongly flagged",
    "catC_contradicted": "Category C CONTRADICTED",
    "position_match": "Position match (LLM judge)",
    "citations_grounded": "Citations matching retrieved papers",
    "mean_latency_s": "Mean latency per question (s)",
    "mean_tokens": "Mean LLM tokens per question",
    "error_rate": "Error rate",
}
PERCENT = {"catB_caught", "catB_via_stale", "catA_flagged", "catC_contradicted",
           "position_match", "citations_grounded", "error_rate"}


def aggregate(per_run: list[dict]) -> dict:
    out = {}
    for key in LABELS:
        vals = [m[key] for m in per_run if m.get(key) is not None]
        out[key] = (statistics.mean(vals), min(vals), max(vals)) if vals else None
    return out


def format_report(name: str, per_run: list[dict], extra: str = "") -> str:
    agg = aggregate(per_run)
    lines = [f"# Benchmark report: {name}", "",
             f"Runs: {len(per_run)}. Questions per run: {per_run[0]['questions'] if per_run else 0}.", "",
             "| Metric | Mean | Min | Max |", "|---|---|---|---|"]
    for key, label in LABELS.items():
        if agg[key] is None:
            lines.append(f"| {label} | n/a | | |")
            continue
        fmt = (lambda v: f"{v * 100:.1f}%") if key in PERCENT else (lambda v: f"{v:,.1f}")
        mean, lo, hi = agg[key]
        lines.append(f"| {label} | {fmt(mean)} | {fmt(lo)} | {fmt(hi)} |")
    if extra:
        lines += ["", extra]
    return "\n".join(lines) + "\n"


def tune_threshold(rows: list[dict], grid=None) -> tuple[float, list[tuple]]:
    """Choose the STALE threshold that maximises Category B recall minus
    Category A flag rate, from first-pass mean reliability. CONTRADICTED
    verdicts count as flagged at every threshold. Ties go to the threshold
    nearest the current default (0.50).

    This is an offline approximation: it scores the first critic pass only.
    In a real run a STALE first pass triggers a retry, which can end in PASS
    or CONTRADICTED, so the test-split report (final verdicts) can differ
    from the tuning table. Use the tuning table to choose the threshold and
    the test report for the published numbers."""
    grid = grid or [round(0.30 + 0.02 * i, 2) for i in range(21)]
    usable = [r for r in rows if not r.get("error") and r.get("first_pass_reliability") not in ("", None)]
    a = [r for r in usable if r["category"] == "A"]
    b = [r for r in usable if r["category"] == "B"]
    table = []
    for t in grid:
        def flagged(r, t=t):
            return r["verdict"] == "CONTRADICTED" or float(r["first_pass_reliability"]) < t
        recall = _rate(b, flagged) or 0.0
        fpr = _rate(a, flagged) or 0.0
        table.append((t, recall, fpr, recall - fpr))
    best = max(table, key=lambda x: (round(x[3], 9), -abs(x[0] - 0.50)))
    return best[0], table


# --- CLI -----------------------------------------------------------------------------

def _run_dir(name: str) -> str:
    return os.path.join(RESULTS_DIR, f"benchmark-{name}")


def _run_files(name: str) -> list[str]:
    d = _run_dir(name)
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith("run") and f.endswith(".csv"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split")
    r = sub.add_parser("run")
    r.add_argument("--split", choices=["tune", "test", "all"], required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    r.add_argument("--pause", type=float, default=0.0, help="seconds between questions (rate limits)")
    for cmd in ("tune", "report"):
        sub.add_parser(cmd).add_argument("--name", required=True)
    args = ap.parse_args(argv)

    questions = load_json(QUESTIONS_F)
    if args.cmd == "split":
        split = make_split(questions)
        with open(SPLITS_F, "w", encoding="utf-8") as f:
            json.dump(split, f, indent=1)
        print(f"tune {len(split['tune'])}, test {len(split['test'])} -> {SPLITS_F}")
        return
    if args.cmd == "run":
        gt = {e["id"]: e for e in load_json(GT_F)}
        ids = set(q["id"] for q in questions) if args.split == "all" else set(load_json(SPLITS_F)[args.split])
        chosen = [q for q in questions if q["id"] in ids]
        if args.limit:
            chosen = chosen[:args.limit]
        print(f"{len(chosen)} questions, {args.repeats} run(s), threshold "
              f"{os.environ.get('RECON_STALE_THRESHOLD', 'default')}")
        for i in range(1, args.repeats + 1):
            run_questions(chosen, gt, os.path.join(_run_dir(args.name), f"run{i}.csv"), pause_s=args.pause)
        return
    files = _run_files(args.name)
    if not files:
        raise SystemExit(f"no run*.csv files in {_run_dir(args.name)}")
    if args.cmd == "tune":
        rows = [row for f in files for row in read_rows(f)]
        best, table = tune_threshold(rows)
        print("threshold  catB_recall  catA_flagged  difference")
        for t, rec, fpr, diff in table:
            print(f"  {t:.2f}       {rec:6.1%}       {fpr:6.1%}      {diff:+.3f}")
        print(f"chosen threshold: {best:.2f}  (set RECON_STALE_THRESHOLD={best:.2f} for the test runs)")
        return
    per_run = [run_metrics(read_rows(f)) for f in files]
    report = format_report(args.name, per_run, extra=(
        f"Threshold: {os.environ.get('RECON_STALE_THRESHOLD', 'default 0.50')}. "
        "Category B n and Category A n depend on the split; see eval/splits.json."))
    path = os.path.join(_run_dir(args.name), "REPORT.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"written to {path}")


if __name__ == "__main__":
    main()
