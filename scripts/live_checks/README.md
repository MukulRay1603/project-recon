# Live checks

Manual scripts from development that call the real APIs (Semantic Scholar,
OpenAlex, DuckDuckGo and the configured LLM). They need a `.env` with an LLM
key and network access, so CI does not run them. Run them from the repo root:

```bash
python scripts/live_checks/check_end_to_end.py
```

`check_end_to_end.py` runs one full pipeline query end to end and prints the verdict,
paper count and latency. The `check_phase*.py` scripts exercise one stage each.
