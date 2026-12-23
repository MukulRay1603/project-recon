# CHANGELOG: RECON

## [Unreleased]

### v2 (December 2026)
- New web page (`web/`, plain HTML/CSS/JS) served by the API: streamed progress, verdict, cited answer with unmatched citations marked, papers with reliability labels, claims, per-step trace. Gradio is now optional.
- Embeddings via fastembed (ONNX Runtime) by default; PyTorch and scikit-learn are no longer required. Semantic Scholar abstracts are embedded in one batch.
- Docker image runs uvicorn on `$PORT`; `render.yaml` for a free Render deploy.
- API rate limit behind a proxy uses the last X-Forwarded-For hop.
- Paper previews: papers drawn as typeset pages in a shelf view, in the reader and as citation hover cards; the preview morphs into the reader where view transitions are supported. Open-access PDF links and venues from OpenAlex and Semantic Scholar.
- Second audit fixes: a failing or malformed source no longer fails the run; cache writes are best effort; a second run cannot start while one is going; busy replies cost no rate token; no-break spaces in questions are kept as spaces; future publication years no longer push reliability above 1; the session log is capped; page files revalidate after a deploy; tabs work with arrow keys.
- Verifier step after the answer: each cited sentence is checked against the cited paper's open-access full text (or abstract) by passage search and an LLM verdict, and later papers' citing sentences from Semantic Scholar are sorted into supporting, contrasting and mentioning. New Checks tab, reader sections and verdict line; `RECON_VERIFY`, `RECON_FULLTEXT` and `RECON_MAX_PDF_MB` settings.
- Label benchmark: 14 sourced pairs in `eval/superseded/` (11 replacements, 3 controls) and a script that scores them; first run without the LLM rating recorded.
- The OpenAlex key is also sent as the `api_key` query parameter, as OpenAlex documents.
- Retraction check: papers OpenAlex marks as retracted are labelled RETRACTED, score 0, are fenced off from the writer and shown in red.
- Third review fixes: the reader no longer slides in a second time after the morph; keyboard focus stays in the reader at the first and last paper; paper tags are readable in dark mode; the Semantic Scholar cache key includes the recency setting and old cache entries load or refetch; blocked browser storage no longer stops the page; a stalled stream gives up after 4 minutes; malformed events show a readable error; the citation preview stays on screen; the page no longer uses a regex that older Safari cannot parse.
- Visual refresh: bundled Geist and Newsreader fonts, compact cards, a sticky header, animated progress, a staged reveal of results with the timeline growing in year order, and an animated paper reader. Motion is turned off when the system asks for reduced motion.
- Redesigned page: stage progress, evidence-by-year timeline, clickable citations, label filters and sorting, and a paper reader with abstract, reliability reason, the sentences that cite the paper and links out. The API now returns abstracts, authors, paper links, web results and a map from each grounded citation to its source.
- Whole-server daily question limit (`RECON_DAILY_LIMIT`, default 100) and a limit on runs at once (`RECON_MAX_CONCURRENT`, default 2); the page explains both and keeps checking while a sleeping free server wakes up.
- Version 1 and the earlier work branches are archived in a private repository.
- Speed and relevance: papers are ranked against the user's question in one embedding batch, with a similarity floor (`RECON_RELEVANCE_FLOOR`, 0.30) and a cap (`RECON_MAX_PAPERS`, 12); OpenAlex no longer adds a most-cited list (it returned famous papers on any topic) and searches conference papers and preprints too; the question itself is searched; keyword queries drop function words. All searches run at once, citation counts come from one batched OpenAlex request, contradiction checks run concurrently, gpt-oss reasoning effort defaults to low (`RECON_REASONING_EFFORT`), the stream sends the answer before the checks, and `/health` warms the embedding model. Measured on one question: answer at 76.2 s before, 18.7 to 26.2 s after (README, Speed).
- Support check sees the paper's title, abstract and two closest passages instead of one passage; the writer is told to state numbers only when the abstract gives them; invisible characters and gpt-oss citation marks no longer break citation matching.
- LLM calls made in worker threads are counted in the per-step trace again.
- Live on GitHub Pages with the API on Render's free plan. Web search uses Tavily first when `TAVILY_API_KEY` is set, because DuckDuckGo timed out from the hosted server; failed PDF downloads are logged with the host and reason.
- New page design. Each cited sentence is highlighted by what its claim check found, with the reason in the margin; a chart shows papers by year and reliability; the reader puts the paper and its checks side by side. The page's fonts are now 51 KB. Fixed: in the claim checks list, every row after the first said "this paper" instead of linking to it.
- Fixed: when an answer uses a paper as the subject of a sentence ("Papers such as Zhang et al. report"), the claim check now keeps the name instead of judging "Papers such as,".
- The writer gives each finding its own sentence and citation, and no longer names opposing camps the papers do not describe. In a before-and-after test, claims not backed by the cited paper fell from 23% to 4% (README, Evaluation).
- Demo recording (`docs/demo.gif`, `docs/demo.mp4`). Number citations are shown as authors and year.
- Each citation in the answer shows whether the cited paper backs that sentence. The result is headed by its question, and verdicts are written in plain words.
- Fixed: on Render all visitors shared one per-minute limit, because the last forwarded address there is an internal proxy. `RECON_TRUST_PROXY` is now the number of proxies.
- Daily question limit per client address (`RECON_CLIENT_DAILY_LIMIT`, default 30), and a notice when a question is outside machine learning.
- Audit fixes (22 December 2026): `pypdf` was missing from `requirements.txt`, so the hosted server read no PDFs; a test now compares imports with the list and CI imports every runtime package in the image. A failed writer call is shown as NO ANSWER and is not saved to the session. The page no longer mixes the saved example with a live run, says when checks did not finish, keeps the reader's scroll position, and announces results to screen readers. "Extra searches" counts searches actually repeated. PDF reading has a time budget, a total download deadline and at most two PDFs in memory. The writer sees up to 1,200 characters of each abstract (was 300). All untrusted text in prompts is fenced. Copies of a paper with the same title are merged.
- Saved example run bundled with the page, and a GitHub Pages workflow so the page loads at once while the free server wakes.

### December 2026 audit (see docs/AUDIT_2026-12.md)
- Ported the November branch work: counter-evidence retrieval, shared Semantic Scholar rate limiter with retries, parallel retrieval, LLM timeouts, streaming UI, unit tests, CI.
- LLM provider is configurable (Groq, Ollama, OpenAI-compatible); default Groq model changed to openai/gpt-oss-120b because llama-3.3-70b-versatile was retired.
- Input validation (length, session id, decay setting) and a bounded request queue.
- Fixed: STALE explanation text, substring stopword removal in search queries, hardcoded year in reliability scoring, unclamped LLM coherence scores, unclosed SQLite connections, crash on corrupt cache files.
- Dependency minimums raised past known advisories; CI adds pip-audit and gitleaks.
- README rewritten to report only results backed by files in the repo; private planning notes removed from the tree.
- Not re-measured: the 130-question benchmark (needs an LLM key).

### December 2026, second pass
- Retrieval works without API keys: OpenAlex (relevance and most-cited lists) for every sub-question, real similarity scores for OpenAlex papers, DOI de-duplication across sources, one Semantic Scholar attempt without a key, web search region fixed. Live median retrieval 36.5 s to 14.4 s (2 runs each).
- Citation check of every answer against the papers the LLM was shown.
- Pydantic validation of LLM JSON replies, item by item, with one retry.
- Untrusted text fenced in `<data>` tags in every prompt.
- Per-step time and token trace in state and the UI; graph compiled once per process.
- `eval/benchmark.py`: stratified tuning/test split, offline threshold tuning, repeated runs, report with mean and range.
- HTTP API (FastAPI) with rate limiting, Dockerfile, Docker build in CI.
- Counter-evidence also searches OpenAlex; citation lookups for reliability run on 4 threads.
- Review fixes: hyphenated terms kept in search queries, DOI de-duplication on retry, citation check handles `e.g.`, particles, lists and ranges, failed benchmark questions retried on resume, API rate limit counted after validation.

### Phase 2: Edge Reliability Scoring + OpenAlex Augmentation
- 2.1: Created src/openalex_utils.py
  - `search_openalex(query, max_results=5)`: keyword search, returns Paper-compatible dicts
  - `get_openalex_by_doi(doi)`: singleton DOI lookup for citation enrichment
  - `get_citation_centrality(doi, citation_count)`: `min(1.0, log1p(count) / log1p(10000))`
  - Abstract reconstruction from OpenAlex inverted index format
  - DOI URL stripping (`https://doi.org/` prefix removed)
  - API key auth via `OPENALEX_API_KEY` env var; graceful degradation without key
- 2.2: Added DOI extraction to retriever_utils.py
  - Added `"externalIds"` to Semantic Scholar API field list
  - Extracts `doi = (r.get("externalIds") or {}).get("DOI", "") or ""`
  - Passes `doi=doi` to Paper constructor
  - Added `doi: str = ""` field to Paper dataclass in state.py (after references, before hybrid_score)
- 2.3: OpenAlex augmentation in retriever.py
  - Triggered when S2 retrieval returns < 12 papers
  - Searches top 2 sub-questions, max 3 results each
  - Deduplicates by DOI and paper_id before merging
  - OpenAlex papers get hybrid_score from semantic sim (0.3) + authority + recency
- 2.4: Created src/reliability.py: three-signal paper reliability scorer
  - Signals: centrality (40%), recency (30%), coherence (30%)
  - Centrality: `min(1.0, log1p(citation_count) / log1p(10000))`
  - Recency: `max(0, 1 - (age_years / 10))`
  - Coherence: batched LLM call (one call for all papers): scores 0–1 relevance to query
  - Dominant signal labels: FOUNDATIONAL / CURRENT / DECLINING / SUPERSEDED
  - FOUNDATIONAL: `centrality >= 0.60 AND (coherence >= 0.65 OR coherence == 0.0)`: coherence passthrough for LLM-off case
  - Returns `{paper_id: ReliabilityScore}` dict
- 2.5: Wired reliability scorer into critic.py
  - `score_papers()` called after high-score paper check
  - STALE threshold changed from `mean_age > 24` to `mean_reliability < 0.40`
  - Falls back to age-based threshold if scorer returns empty
  - `paper_reliability_scores` added to ResearchState TypedDict
  - Scores serialised to `{pid: rs.__dict__}` in all non-INSUFFICIENT critic return paths
- 2.6: Added per-paper trust summary to synthesizer output
  - Reads `paper_reliability_scores` from state after synthesis
  - Appends `## Evidence Trust Summary` block to `synthesized_position`
  - Color-coded signal labels: HIGH (FOUNDATIONAL/CURRENT), MEDIUM (DECLINING), LOW (SUPERSEDED)
  - Trust summary included in `export_md` via `_build_export_md`
- Warning fix: `_headers()` in openalex_utils.py downgraded from WARNING to DEBUG when API key absent (was spamming 14+ warnings per query during centrality scoring)
- Eval results (recon_linear_v2_full, 130Q):
  - Staleness (STALE verdict): 32.3% (42/130): down from 52% v1; reliability-based threshold is more precise, fewer false-positive STALE calls
  - Contradiction catch rate: 0% (retriever still returns adjacent-topic papers, not opposing-camp pairs: known gap, deferred)
  - Position accuracy (MATCH): 44.6% (58/130): unchanged vs v1 43.9%

### Phase 1: Integrity + Critic Fix
- 1.1: Archived patch_contradiction.py to eval/archived/ with README
- 1.2: Fixed critic_node: STALE and CONTRADICTED checks now run in parallel
  - Removed short-circuit: STALE no longer blocks CONTRADICTED
  - When both fire, CONTRADICTED wins (richer signal)
  - Removed **state spread from all return paths for consistency
  - All 5 return paths now have identical key shape
  - Added missing retry_count to FORCED_PASS path
- 1.3: Ran full 130Q eval on v2 recon_linear
  - Staleness catch rate: 48% (vs 52% v1: within run-to-run variance, confirmed same methodology)
  - Contradiction catch rate: 0% (root cause: retriever finds adjacent-topic papers, not opposing-camp pairs; gap filter also too coarse for ML field: 2yr filter blocks most recent paper pairs)
  - Position accuracy (MATCH): 44.6% vs v1 43.9%
  - Cat C has no ground truth in ground_truth.json: contradiction_caught is critic-behavior only
  - Gap filter lowered to 1yr and tested on all 30 Cat C questions: reverted, no improvement (CONTRADICTED still 0/30); problem is in the retriever, not the filter

### Phase 0: Branch Setup
- Created v2-edge-reliability branch from main
- Added CHANGELOG.md
- v1 remains on main branch, deployed to HF Spaces
- All v2 development happens on this branch
