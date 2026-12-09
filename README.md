---
title: RECON
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.16.0
app_file: app.py
pinned: true
license: mit
short_description: Multi-agent ML literature research with staleness detection
---

# RECON: stale-evidence detection for literature search

[![ci](https://github.com/MukulRay1603/project-recon/actions/workflows/tests.yml/badge.svg)](https://github.com/MukulRay1603/project-recon/actions/workflows/tests.yml)

RECON answers research questions about machine learning from published papers, and checks whether the papers it found are still current before it writes the answer.

Standard retrieval-augmented generation (RAG) ranks papers by similarity to the question. A highly cited 2019 paper can rank first even when a 2023 paper has replaced its main result. RECON adds a critic step that scores each paper's reliability, flags evidence that looks stale or contradicted, and sends the search back with rewritten queries before answering.

- **Live demo:** [huggingface.co/spaces/MukulRay/recon](https://huggingface.co/spaces/MukulRay/recon) (see [Deployment status](#deployment-status))
- **Stack:** Python, LangGraph, Groq or a local Ollama model, Semantic Scholar, OpenAlex, sentence-transformers, SQLite, Gradio

## How it works

```
session_loader -> planner -> retriever -> counter_evidence -> critic -> synthesizer -> END
                                                               |
                                               retry_retriever (at most 2 retries)
```

| Step | What it does |
|---|---|
| Planner | Splits the question into 2 or 3 sub-questions: foundational work, recent work, open problems. |
| Retriever | Searches Semantic Scholar per sub-question (in parallel, behind one shared rate limiter), adds OpenAlex results when fewer than 12 papers come back, and runs a DuckDuckGo web search. Ranks papers by `0.5 x similarity + 0.3 x recency + 0.2 x citations`. |
| Counter-evidence | Searches for critiques and failed replications of the claim. These papers are kept apart and used only by the contradiction check. Turn off with `RECON_COUNTER_EVIDENCE=0`. |
| Critic | Scores each paper's reliability (below), then returns PASS, STALE, CONTRADICTED or INSUFFICIENT. Anything but PASS rewrites the queries and retries. |
| Synthesizer | Writes a cited brief (overview, findings, debates, outlook), extracts claims with confidence levels, and appends a per-paper trust summary. |

**Reliability score** (`src/reliability.py`), per paper:

```
reliability = 0.4 x citation_centrality + 0.3 x recency + 0.3 x content_coherence
```

- `citation_centrality = min(1, log(1 + citations) / log(1 + 10000))`, with citation counts from OpenAlex.
- `recency = max(0, 1 - age_in_years / 20)`.
- `content_coherence` is one batched LLM call that rates whether each abstract still matches current understanding (0 to 1).

Each paper gets a label: FOUNDATIONAL (highly cited and still coherent, whatever its age), CURRENT, DECLINING or SUPERSEDED. The critic returns STALE when the mean reliability of the retrieved papers is below 0.50.

## Run it locally

Requires Python 3.10 or newer. Everything below runs at no cost.

```bash
git clone https://github.com/MukulRay1603/project-recon
cd project-recon
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-app.txt
cp .env.example .env             # then fill in one LLM option
python app.py                    # opens http://127.0.0.1:7860
```

Pick one LLM option in `.env`:

| Option | Settings | Cost |
|---|---|---|
| Groq (default) | `GROQ_API_KEY` from [console.groq.com](https://console.groq.com) | Free tier, rate limited |
| Local model with Ollama | `RECON_LLM_PROVIDER=ollama`, `pip install langchain-ollama`, `ollama pull qwen3:4b` | Free, runs on your machine |
| Any OpenAI-compatible endpoint | `RECON_LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `RECON_LLM_MODEL`, `RECON_LLM_BASE_URL`, `pip install langchain-openai` | Depends on the provider |

Optional keys: `S2_API_KEY` (Semantic Scholar, faster rate limit), `OPENALEX_API_KEY` (free, larger daily budget), `TAVILY_API_KEY` (web search fallback). Keys are read only from environment variables or `.env`, which git ignores. The app never shows a key, only whether one is set.

Only the Groq path has been run end to end. The Ollama and OpenAI-compatible paths are covered by configuration tests only.

## Tests and CI

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests
```

The unit tests need no network and no API keys; network calls and the LLM are replaced with fakes. They cover the rate limiter and retry logic, parallel retrieval, counter-evidence queries, the critic's verdict rules, the reliability scorer, input validation and the UI rendering (including HTML escaping).

GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs on every push and pull request: ruff, the unit tests, `pip-audit` against known CVEs, and a gitleaks secret scan of the full history.

Scripts that call the real APIs are in [`scripts/live_checks/`](scripts/live_checks/) and are run by hand.

## Evaluation

The benchmark has 130 questions from ML survey papers (`eval/questions.json`, `eval/ground_truth.json`):

- Category A, 50 questions: settled findings. The system should not flag these.
- Category B, 50 questions: findings that later work replaced. The system should flag these as stale.
- Category C, 30 questions: contested findings.

**Staleness catch rate** is the share of Category B questions where the critic returned STALE or CONTRADICTED. **Position match** is the share of all 130 answers that an LLM judge rated as matching the ground truth.

Results from [`eval/results/summary.csv`](eval/results/summary.csv), measured in April 2026 with Llama 3.3 70B on Groq (`python eval/run_eval.py`):

| Architecture | Staleness catch rate (Cat B, n=50) | Position match (n=130) | Mean latency |
|---|---|---|---|
| Single-pass RAG | 0% | 32.3% | 4.8 s |
| Multi-agent, no critic | 0% | 44.6% | 23.9 s |
| RECON v1, no recency decay | 42% | 47.7% | 21.8 s |
| RECON v1, linear decay | 52% | 43.9% | 17.1 s |
| RECON v1, log decay | 38% | 43.1% | 15.9 s |

How to read these numbers:

- These are single runs. Run-to-run variation was not measured; a rerun of the linear setup in April, after a critic bug fix, gave 48%.
- The multi-agent baselines have no critic, so they cannot flag staleness by design. Their 0% shows the metric only rewards the critic step, not that baselines are bad at answering.
- RECON v1 does not improve position match over the multi-agent baseline.
- The `contradiction_catch_rate` column in the CSV came from an eval-time scorer that was later found to inflate results and was archived (`eval/archived/`). It is not reported here. Measured with the critic's own verdicts, contradiction detection was 0 of 30 on Category C.
- Category A false-positive rates were not measured for these runs.

**The current version (v2, reliability-based critic) has not been fully re-measured.** During development the v2 STALE threshold was raised from 0.40 to 0.50 using this same benchmark, which gave 22 of 50 (44%) on Category B. That threshold was tuned on the test set, the raw result file was not saved, and the LLM used then (Llama 3.3 70B) has since been retired by Groq. Treat it as a development figure, not a result. To re-measure with the current code:

```bash
RECON_EVAL_OUTPUT=eval/results/v2_rerun.csv python eval/run_v2_eval.py
```

It prints the Category B catch rate split into STALE and CONTRADICTED, the Category C contradiction rate, and the Category A flag rate.

## Limitations

- Contradiction detection was 0 of 30 in the last measured run. Similarity search returns papers that agree with each other. The counter-evidence step was added to address this and has not yet been measured.
- Reliability depends on an LLM rating of each abstract and on citation counts, which favour older papers.
- The LLM sees paper abstracts and the user's question, so a crafted abstract or question can steer its output. Answers are rendered as sanitized Markdown, and all other page content is HTML-escaped.
- Retrieval depends on free public APIs with rate limits. When a source fails, RECON continues with fewer papers instead of stopping.

## Privacy

Each question, the answer and the critic verdict are stored in a local SQLite file (`data/sessions.db`, git-ignored) for session memory and evaluation logging. On Hugging Face Spaces that disk is not persistent. Do not enter private information in a public deployment.

## Deployment status

The Space runs on the free CPU tier and sleeps when unused. As of December 2026 the deployed version predates this README: it pins Gradio 6.10.0 and calls a Groq model that has been retired, so it needs a redeploy from this repository (with `GROQ_API_KEY` set as a Space secret) before it can answer questions.

## Project layout

```
app.py                     Gradio UI (streams each step's progress)
src/graph.py               LangGraph state machine
src/agents/                planner, retriever, counter_evidence, critic, synthesizer
src/reliability.py         per-paper reliability score
src/retriever_utils.py     Semantic Scholar, web search, ranking, rate limiter, cache
src/openalex_utils.py      OpenAlex search and citation counts
src/llm_config.py          LLM provider selection (Groq, Ollama, OpenAI-compatible)
src/memory.py              SQLite session memory and verdict log
eval/                      benchmark, runners and results
tests/                     unit tests (no network)
scripts/live_checks/       manual scripts against live APIs
docs/AUDIT_2026-12.md      December 2026 audit and fix list
```

## License

MIT. Built by Mukul Rayana ([@MukulRay1603](https://github.com/MukulRay1603)).
