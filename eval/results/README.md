# Eval results

`summary.csv` holds the April 2026 run of `eval/run_eval.py` (130 questions, Llama 3.3 70B on Groq).

| Column | Meaning | Valid? |
|---|---|---|
| `position_match_rate` | Share of all 130 answers an LLM judge rated MATCH against ground truth | Yes |
| `staleness_catch_rate` | Share of Category B (n=50) where the critic returned STALE or CONTRADICTED | Yes |
| `contradiction_catch_rate` | Category C (n=30) | **No.** Produced by the eval-time scorer archived in `eval/archived/`, which inflated results. The critic's own CONTRADICTED rate on Category C was 0 of 30. |
| `avg_latency_ms`, `retry_rate`, `error_rate` | Per-question means | Yes |

Each row is a single run; run-to-run variation was not measured. Per-question CSVs are git-ignored.
