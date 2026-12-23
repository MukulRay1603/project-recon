# RECON: stale-evidence detection for literature search

[![ci](https://github.com/MukulRay1603/project-recon/actions/workflows/tests.yml/badge.svg)](https://github.com/MukulRay1603/project-recon/actions/workflows/tests.yml)

RECON answers research questions about machine learning from published papers, and checks whether the papers it found are still current before it writes the answer.

Standard retrieval-augmented generation (RAG) ranks papers by similarity to the question. A highly cited 2019 paper can rank first even when a 2023 paper has replaced its main result. RECON adds a critic step that scores each paper's reliability, flags evidence that looks stale or contradicted, and sends the search back with rewritten queries before answering.

- **Live demo:** <https://mukulray1603.github.io/project-recon/>. The page and its saved example load at once; the free server behind it sleeps when idle and can take about a minute to wake for a live question.
- **Stack:** Python, LangGraph, FastAPI, Groq or a local Ollama model, OpenAlex, Semantic Scholar, ONNX Runtime embeddings (all-MiniLM-L6-v2), SQLite, a plain HTML/JS page
- **Version 1:** the original Gradio app and earlier work branches are archived in a private repository.

![A question typed into RECON, the pipeline steps, the cited answer with each cited sentence highlighted by what its check found, and a cited paper opened next to its checks](docs/demo.gif)

*A real local run, recorded on 23 December 2026. Only the waiting is sped up, and the recording says where ([video](docs/demo.mp4)).*

## How it works

```
session_loader -> planner -> retriever -> counter_evidence -> critic -> synthesizer -> verifier -> END
                                                               |
                                               retry_retriever (one extra search)
```

| Step | What it does |
|---|---|
| Planner | Splits the question into 2 or 3 sub-questions: foundational work, recent work, open problems. |
| Retriever | All searches run at once: OpenAlex (journal articles, conference papers, preprints and reviews) for the question itself and for each sub-question, Semantic Scholar (one shared rate limiter) and a web search (Tavily when its key is set, otherwise DuckDuckGo). Papers are de-duplicated by DOI, then embedded in one batch and compared with the user's question. Papers below a similarity of 0.30 are dropped and the best 12 are kept, ranked by `0.5 x similarity + 0.3 x recency + 0.2 x citations`. |
| Counter-evidence | Searches for critiques and failed replications of the claim. These papers are kept apart and used only by the contradiction check. Turn off with `RECON_COUNTER_EVIDENCE=0`. |
| Critic | Scores each paper's reliability (below), then returns PASS, STALE, CONTRADICTED or INSUFFICIENT. Anything but PASS rewrites the queries and searches once more, then the answer is written with the verdict shown. |
| Synthesizer | Writes a cited brief (overview, findings, debates, outlook), checks every citation against the papers it was given, extracts claims with confidence levels, and appends a per-paper trust summary. |
| Verifier | Checks the written answer against the papers' own text, and reads how later papers cite each cited paper (below). Turn off with `RECON_VERIFY=0`. |

**Reliability score** (`src/reliability.py`), per paper:

```
reliability = 0.4 x citation_centrality + 0.3 x recency + 0.3 x content_coherence
```

- `citation_centrality = min(1, log(1 + citations) / log(1 + 10000))`, with citation counts from OpenAlex (one request for up to 50 papers).
- `recency = max(0, 1 - age_in_years / 20)`.
- `content_coherence` is one batched LLM call that rates whether each abstract still matches current understanding (0 to 1).

Each paper gets a label: FOUNDATIONAL (highly cited and still coherent, whatever its age), CURRENT, DECLINING or SUPERSEDED. The critic returns STALE when the mean reliability of the retrieved papers is below 0.50.

Papers that OpenAlex marks as retracted get the label RETRACTED and a score of 0. The flag comes from the same DOI lookup that fetches citation counts, so it costs no extra request. The writer is told not to use them as evidence, and the page marks them in red.

**Verifier** (`src/verify.py`). The citation check above only confirms that a cited paper was retrieved. The verifier checks what the paper says:

- **Support check:** for each answer sentence that cites a paper, it downloads the open-access PDF when OpenAlex or Semantic Scholar lists one (up to 15 MB, or 8 MB on the Render blueprint, and 30 pages; PDFs not read within `RECON_FULLTEXT_BUDGET_S`, 45 s by default and 25 s on Render, fall back to the abstract; public addresses only, every redirect checked) and otherwise uses the abstract. A word-overlap shortlist and the embedding model pick the two closest passages, and one LLM call judges each sentence SUPPORTED, PARTIAL or NOT_SUPPORTED against them, the paper's title and its abstract. The page shows the verdict and the passage. `RECON_FULLTEXT=0` skips the PDFs.
- **Citation stance:** for each cited paper, up to 100 sentences in which later papers cite it come from Semantic Scholar. Phrases such as "failed to replicate" or "consistent with" pick candidates, and an LLM call confirms which are supporting or contrasting. Without an LLM the phrase match is shown and labelled as such.

Measured on one paper (Hoffmann et al., 2022, 48,346 characters of text, cold cache, no LLM key): 8.7 to 11.6 s to download and read the PDF, 2.3 s for the passage search including loading the model, 0.7 s for the citation contexts (`scripts/live_checks/check_verify_live.py`).

### Speed

Measured on 19 December 2026 on one Windows PC with other jobs using the CPU, with no cached API answers, Groq's openai/gpt-oss-120b and all three API keys set. "Answer shown" is when the page receives the answer; the support and stance checks follow. The "before" answer time is the sum of the step times up to the writer. The "after" runs span the fixes listed below, made the same day, so they are not all from identical code.

| Question | Before (1 run) | After: answer shown | After: checks done |
|---|---|---|---|
| Is batch normalization still needed in modern transformers? | 76.2 s answer, 95.1 s in all | 18.7 to 26.2 s (4 runs) | 26.9 to 33.3 s |
| Is speculative decoding lossless in practice? | not measured | 18.3 to 19.6 s (3 runs) | 18.3 to 30.9 s |
| Are LSTMs still competitive with transformers for time series? | not measured | 19.7 s (1 run) | 31.3 s |
| Does dropout still help when training large language models? | not measured | 19.3 s (1 run) | 23.5 s |

On the free Render server (0.1 CPU; 23 December 2026, one run each) the speculative decoding question showed its answer at 38.9 s and 42.8 s in two runs. Reading the papers' PDFs is slow there: with the 45 s budget the checks finished at 101.7 s with full text for all 10 checked claims; with the 25 s budget now set for Render they finished at 88.5 s with full text for 6 of 11. The other claims were checked against abstracts. Five later runs on the same day, after the writer's instructions changed: with one search the answer showed at 35.7 to 42.4 s (3 runs, checks done at 64.3 to 79.9 s). When the critic judges the evidence stale and searches again, it takes longer: 60.8 s in one run, and 76.8 s in one just after a restart (checks done at 92.1 and 114.7 s).

What changed:

- **Off-topic papers removed.** Keyword searches returned many papers that shared only a word with the question (for "batch normalization", papers on batch air flotation and graduate batches). They lowered the mean reliability, the critic returned STALE and searched again, and the writer was shown them. The run before the change kept 49 papers; the relevance floor and cap keep 12. The question is also searched directly, and the keyword builder drops function words: "Is batch normalization still needed in modern transformers?" used to become "is batch normalization still needed modern", losing "transformers".
- **Less model thinking.** gpt-oss models reason before answering. `RECON_REASONING_EFFORT=low` (the default) cut a planner call from 292 to 89 output tokens; the writer uses `medium`.
- **Fewer round trips.** All searches start at once; citation counts for every paper come from one OpenAlex request instead of one per paper; the contradiction checks run at once, and at the same time as the reliability rating.
- **Answer first.** The page shows the answer as soon as it is written and fills in the checks when they finish.
- **Warm start.** The first `/health` call (the host's health check or the page opening) loads the embedding model in the background (4.4 s measured).

Quality on the same questions after the change: all citations in the 3 runs after the last fix matched a retrieved paper (17 of 17, 17 of 17, 9 of 9). The share of cited sentences that the support check found backed by the paper text varied between 1 of 5 and 7 of 9; the check flags sentences that claim more than the cited paper says. The 130-question staleness benchmark below was not re-run after this change, and the retrieval it measured has changed, so its numbers describe the earlier pipeline.

**Safeguards around the LLM:**

- **Citation check:** every `[Author, Year]` or `[3]` citation in the answer is matched against the papers the LLM was shown. Citations that match nothing are listed under the answer, and the share that match is shown with the verdict.
- **Typed replies:** JSON replies are validated against Pydantic schemas item by item, with one retry, so one malformed field no longer drops a whole reply.
- **Untrusted text is fenced:** titles, authors, abstracts, web snippets, earlier session text and the question are wrapped in `<data>` tags, and every system prompt says to treat that text as information, never as instructions.
- **Per-step trace:** each step's time, LLM calls and tokens are recorded and shown under the verdict.

## The web page

The answer is shown as a marked-up page. Each cited sentence is highlighted by what its check found: green for backed, yellow for partly backed, pink for not backed. Those three colours mean nothing else on the page.

- **Saved example:** "Open this finished example" shows a real result recorded on 23 December 2026 (`web/example.json`) at once, without the server. The front page quotes three sentences from it, and a test fails if the quotes and the file differ.
- **Progress:** six stages (plan, search, disagree, critique, write, check) fill in as the pipeline streams them, with a clock. The answer appears when it is written; the highlights follow when the checks finish.
- **Margin notes:** beside each checked sentence, the verdict, the reason and the paper. On small screens, tapping a highlight opens its note under the paragraph.
- **Summary:** the critic's verdict, how many claim checks came out backed, partly backed and not backed, citations that match a retrieved paper, extra searches and run time.
- **Evidence chart:** every paper by year and reliability score, coloured by its label and sized by citations. Counter-evidence is not scored, so it has its own lane.
- **Papers:** each paper is drawn as its first page (venue, title, authors, abstract), or switch to a list. Filter by label and sort. Tabs hold the counter-evidence, claim checks, extracted claims and web results.
- **Reader:** the paper on one side, and on the other a Read PDF button when there is an open-access copy, the reliability score with its reason, the claim checks with the passage used, and how later papers cite it. Arrow keys move between papers.
- **Export:** copy the answer or download it as Markdown with a reference list.

Text written by RECON is set in a sans-serif and text from papers in a serif. The page is plain HTML, CSS and JavaScript with no build step and no external requests besides the API. The two font files in `web/fonts/` (51 KB together) are cut down from Mona Sans, under the SIL Open Font License, and renamed because the licence reserves the name. The page follows the system light or dark setting, respects reduced motion and works on phones.

## Run it locally

Requires Python 3.10 or newer. Everything below runs at no cost.

```bash
git clone https://github.com/MukulRay1603/project-recon
cd project-recon
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then fill in one LLM option
uvicorn api:app --port 8000      # open http://127.0.0.1:8000
```

The older Gradio interface still works: `pip install -r requirements-app.txt`, then `python app.py`.

Pick one LLM option in `.env`:

| Option | Settings | Cost |
|---|---|---|
| Groq (default) | `GROQ_API_KEY` from [console.groq.com](https://console.groq.com) | Free tier, rate limited |
| Local model with Ollama | `RECON_LLM_PROVIDER=ollama`, `pip install langchain-ollama`, `ollama pull qwen3:4b` | Free, runs on your machine |
| Any OpenAI-compatible endpoint | `RECON_LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `RECON_LLM_MODEL`, `RECON_LLM_BASE_URL`, `pip install langchain-openai` | Depends on the provider |

Optional keys: `S2_API_KEY` (Semantic Scholar, faster rate limit), `OPENALEX_API_KEY` (free at openalex.org/settings/api; without it every caller on the same network shares one small daily budget, which a public deployment uses up quickly), `TAVILY_API_KEY` (web search, used before DuckDuckGo when set). Keys are read only from environment variables or `.env`, which git ignores. The app never shows a key, only whether one is set.

Only the Groq path has been run end to end. The Ollama and OpenAI-compatible paths are covered by configuration tests only.

## Tests and CI

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests
```

The unit tests need no network and no API keys; network calls and the LLM are replaced with fakes. They cover retrieval (rate limiting, retries, parallel fetch, de-duplication), the critic's verdict rules, the reliability scorer, reply parsing, the citation check, prompt fencing, tracing, the benchmark tooling, input validation, the HTTP API and the UI rendering.

GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs on every push and pull request: ruff, the unit tests, `pip-audit` against known CVEs, a gitleaks secret scan of the full history, and a Docker image build with an import smoke test.

### Retrieval without API keys (measured)

`scripts/live_checks/check_retrieval_live.py` runs the real retriever on three sub-questions with an empty cache and no API keys. Without a key, Semantic Scholar's shared pool answered HTTP 429 to every request in one run (12 of 12 attempts) and to 11 of 12 in a later pair of runs, so the old code spent most of its time retrying and fell back to OpenAlex. December 2026, two runs per version:

| Version | Median retrieval time | Papers per run |
|---|---|---|
| Before (S2 first, OpenAlex fallback) | 36.5 s | 6, 6 |
| After (OpenAlex per sub-question, one S2 attempt without a key) | 14.4 s | 11, 6 |

Two runs each against live services, so treat these as indicative. With an `S2_API_KEY` the retriever keeps three retries for Semantic Scholar.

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

**The current version has not been re-measured.** During development the v2 STALE threshold was raised from 0.40 to 0.50 using this same benchmark, which gave 22 of 50 (44%) on Category B. That threshold was tuned on the test set, the raw result file was not saved, and the LLM used then (Llama 3.3 70B) has since been retired by Groq. Treat it as a development figure, not a result.

`eval/benchmark.py` measures the current code properly. It uses a fixed, stratified split (`eval/splits.json`: 52 tuning and 78 test questions), tunes the threshold on the tuning split only, and repeats test runs:

```bash
python eval/benchmark.py run --split tune --name tune --repeats 1
python eval/benchmark.py tune --name tune            # prints the chosen threshold
RECON_STALE_THRESHOLD=0.xx python eval/benchmark.py run --split test --name test --repeats 3
python eval/benchmark.py report --name test          # writes eval/results/benchmark-test/REPORT.md
```

The report gives the mean, minimum and maximum over runs for these metrics:

- Category B caught, split into STALE and CONTRADICTED
- Category A wrongly flagged
- Category C contradictions
- Position match
- Citation grounding
- Latency
- Tokens

The per-question CSVs are committed with the report.

### Do the cited papers back the answer? (measured)

The writer's instructions were changed on 23 December 2026: one finding per sentence with its own citation, no citation on the writer's own conclusions, and no invented "camps". Both versions wrote answers from the same retrieved papers for 8 questions, twice each (16 answers per version). Every cited sentence was then judged against the cited paper. Per-answer data: [`eval/results/citing_prompt_2026-12-23.csv`](eval/results/citing_prompt_2026-12-23.csv).

| Writer instructions | Claims checked | Backed | Partly backed | Not backed | Words per answer |
|---|---|---|---|---|---|
| Before | 180 | 92 (51%) | 47 (26%) | 41 (23%) | 426 |
| After | 140 | 101 (72%) | 33 (24%) | 6 (4%) | 400 |

The judge is the same model that writes the answers (gpt-oss-120b) and its verdicts were not checked by a person, so read this as a comparison of the two versions, not as an accuracy score. Eight questions is a small sample.

### Reliability labels against known replacements

`eval/superseded/pairs.json` holds 14 pairs of papers, each with a question and a sourced reason. In 11 pairs the later paper replaced the older one's result (Chinchilla and Kaplan's scaling laws, diffusion models and GANs, the Transformer and recurrent translation models, and others). In 3 control pairs a later paper proposed a replacement that did not displace the original (Adam and AMSGrad, batch normalization and SELU, ResNet and FractalNet). Without the controls, a rule that always prefers newer papers would score perfectly. `python eval/superseded/run.py` fetches each paper from OpenAlex and scores the pair for its question.

Measured December 2026, one run each (results in `eval/superseded/results/`). The app uses the LLM rating; the first row shows the score without it.

| Run | Replaced pairs ranked correctly | Older paper flagged as DECLINING or SUPERSEDED | Controls ranked correctly | Control originals kept (not flagged) |
|---|---|---|---|---|
| Without LLM rating (`--no-llm`) | 11 of 11 | 10 of 11 | 1 of 3 | 0 of 3 |
| With LLM rating (openai/gpt-oss-120b on Groq) | 11 of 11 | 4 of 11 | 2 of 3 | 3 of 3 |
| With LLM rating, low reasoning effort and batched citation lookup | 11 of 11 | 5 of 11 | 2 of 3 | 3 of 3 |

Without the LLM rating the score mostly prefers newer papers: the FOUNDATIONAL label needs a coherence rating of at least 0.65, and the recency value used in its place stays below that for papers older than 7 years, so Adam, batch normalization and ResNet were all flagged. With the LLM rating the controls are kept, and every replacement still outscores the paper it replaced, but 7 of the 11 replaced papers are labelled FOUNDATIONAL rather than flagged. The label reads "highly cited and still coherent", which is defensible for papers such as word2vec or the original Transformer translation work; the ranking, not the label, is what separates them. The one wrong control is Adam against AMSGrad, where AMSGrad scored 0.78 against 0.73. Fourteen pairs is a small set, so these are indications, not rates.

## HTTP API and Docker

```bash
uvicorn api:app --port 8000          # docs at http://127.0.0.1:8000/docs
curl -X POST localhost:8000/research -H "Content-Type: application/json" \
     -d '{"question": "Is speculative decoding lossless in practice?"}'
```

`GET /` serves the web page. The API has three endpoints:

- `GET /health` reports the configuration.
- `POST /research` returns the verdict, answer, claims, papers with reliability labels, citation check and per-step trace as JSON.
- `POST /research/stream` sends one server-sent `step` event per pipeline step, a `result` event as soon as the answer is written, and a `checks` event with the verifier's findings.

Inputs follow the same rules as the UI. Four in-memory limits (per process) keep a free deployment within its LLM quota and memory:

| Limit | Default | Setting | Reply when reached |
| --- | --- | --- | --- |
| Per client address | 5 questions a minute | | 429 |
| Per client address, per day | 30 questions (UTC day) | `RECON_CLIENT_DAILY_LIMIT` | 429 until 00:00 UTC |
| Whole server | 100 questions a day (UTC) | `RECON_DAILY_LIMIT` | 429 until 00:00 UTC |
| Running at once | 2 | `RECON_MAX_CONCURRENT` | 503 with `Retry-After: 60` |

Rejected input and busy replies do not count toward the daily limit or the per-client limit. `/health` reports `daily_remaining`. Behind a reverse proxy, set `RECON_TRUST_PROXY` to the number of proxies (1 for a single one, 3 on Render) so the per-client limit uses the visitor's address and not a proxy's. If the host puts a CDN in front and sets its own client-address header (for example `True-Client-IP`), set `RECON_CLIENT_IP_HEADER` to that header instead; only do this when the host overwrites the header, or clients could forge it. The session log keeps the newest `RECON_MAX_LOG_ROWS` rows per table (default 5,000).

```bash
docker build -t recon .
docker run -p 8000:8000 --env-file .env recon     # page at http://127.0.0.1:8000, API docs at /docs
```

CI builds the image and checks that every runtime package imports and the embedding model runs. Render runs the same image. The daily count is kept in memory, so it starts again when a sleeping server wakes.

## Limitations

- Contradiction detection was 0 of 30 in the last measured run. Similarity search returns papers that agree with each other. The counter-evidence step was added to address this and has not yet been measured.
- The citation check matches surname and year, and recognises the common forms (`[e.g., Vaswani et al., 2017]`, `[van der Berg et al., 2020]`, `[1-3]`). It catches invented sources, but not a real paper cited for something it does not say.
- Reliability depends on an LLM rating of each abstract and on citation counts, which favour older papers. The weights and label thresholds are set by hand and have not been checked against a labelled set of superseded results.
- The retraction check relies on OpenAlex's flag and only covers papers with a DOI.
- The support check judges each sentence against one passage. A claim spread over several passages can be marked PARTIAL or NOT_SUPPORTED when the paper does back it, and papers without an open PDF are checked against the abstract only. Its agreement with human judgement has not been measured.
- Citation stance covers what Semantic Scholar indexes; most citing sentences only mention a paper, so the supporting and contrasting counts are small. The phrase list and the LLM classification have not been measured against labelled data.
- The LLM sees paper abstracts and the user's question. That text is fenced and labelled as data in every prompt, which narrows prompt injection but cannot rule it out. Answers are rendered as sanitized Markdown, and all other page content is HTML-escaped.
- Retrieval depends on free public APIs with rate limits. When a source fails, RECON continues with fewer papers instead of stopping.

## Privacy

Each question, the answer and the critic verdict are stored in a local SQLite file (`data/sessions.db`, git-ignored) for session memory and evaluation logging. On Hugging Face Spaces that disk is not persistent. Do not enter private information in a public deployment.

## Deployment

The server is one Docker image (no PyTorch) that serves the page and the API.

Memory, measured on Windows in December 2026 (resident set size of the server process):

| Embedding backend | After loading the model | After a full pipeline run* |
|---|---|---|
| fastembed, ONNX (default) | 228 MB | 356 MB peak |
| sentence-transformers, PyTorch | 592 MB | not run |

\*Live retrieval with a stand-in LLM (`scripts/live_checks/check_pipeline_stub_llm.py`). Both backends returned the same vectors for 33 test texts (cosine 1.0000 between them). Memory on a Linux host will differ somewhat; it has not been measured there yet.

Free options checked in December 2026:

| Host | Free allowance | Notes |
|---|---|---|
| [Render](https://render.com/docs/free) (recommended) | 750 instance hours a month, sleeps after 15 minutes idle, wakes in about a minute | `render.yaml` in this repo: New > Blueprint, then paste `GROQ_API_KEY` when asked. Render may ask for a card to verify the account. |
| [Google Cloud Run](https://cloud.google.com/run/pricing) | 180,000 vCPU-seconds and 360,000 GiB-seconds a month | A faster CPU than Render's free plan, but billing is tied to a Google Cloud billing account. Not tested with this repo. |
| Koyeb | Its [pricing page](https://www.koyeb.com/pricing) listed no free web service on 23 December 2026 | |
| Hugging Face Spaces | Creating a Gradio or Docker Space on CPU now requires a paid plan ([docs](https://huggingface.co/docs/hub/en/spaces-overview)) | The old v1 Space is no longer the recommended home. |

**Fast first visit.** A free server sleeps when idle, and the page it serves waits for it to wake. `.github/workflows/pages.yml` publishes the page to GitHub Pages instead, which loads at once: set the repository variable `RECON_API_URL` to the server's address (for example `https://recon.onrender.com`), turn on Pages with "GitHub Actions" as the source, and keep `RECON_CORS_ORIGINS` (set in `render.yaml`) pointing at the Pages address. Opening the page calls `/health`, which wakes the server, and the saved example can be read meanwhile. The workflow is skipped while `RECON_API_URL` is unset.

Free hosts allow about 512 MB, which is why the ONNX backend is the default. They have ephemeral disks, so session memory (`data/sessions.db`) is lost on each restart or sleep. Each run uses the Groq free tier of whoever deploys it; the API limits each client to 5 accepted requests a minute.

## Project layout

```
app.py                     older Gradio UI (optional)
api.py                     HTTP API (FastAPI); also serves the page
web/                       the v2 page (HTML, CSS, JavaScript; no build step)
render.yaml                Render deploy blueprint
src/graph.py               LangGraph state machine
src/agents/                planner, retriever, counter_evidence, critic, synthesizer
src/relevance.py           similarity to the question, relevance floor and cap
src/reliability.py         per-paper reliability score
src/verify.py              support check against paper text, citation stance
src/retriever_utils.py     Semantic Scholar, web search, ranking, rate limiter, cache
src/openalex_utils.py      OpenAlex search and citation counts
src/llm_config.py          LLM provider selection (Groq, Ollama, OpenAI-compatible)
src/llm_parsing.py         schema validation of LLM replies
src/citations.py           citation check against retrieved papers
src/prompt_safety.py       fencing of untrusted text in prompts
src/tracing.py             per-step time and token trace
src/validation.py          input validation shared by UI and API
src/embeddings.py          embedding backends (ONNX by default, PyTorch optional)
src/memory.py              SQLite session memory and verdict log
eval/benchmark.py          split, tuning, repeated runs and report
eval/                      questions, ground truth, older runners and results
tests/                     unit tests (no network)
scripts/live_checks/       manual scripts against live APIs
docs/AUDIT_2026-12.md      December 2026 audit and fix list
```

## License

MIT. Built by Mukul Rayana ([@MukulRay1603](https://github.com/MukulRay1603)).
