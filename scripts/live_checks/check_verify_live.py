"""Live check of the verify step: a real open-access PDF, real citing sentences
from Semantic Scholar, and the real embedding model. Uses the LLM only if one
is configured. Run: python scripts/live_checks/check_verify_live.py
"""
import os
import sys
import tempfile
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("RECON_CACHE_DIR", tempfile.mkdtemp(prefix="recon-verify-"))  # empty cache

from src import verify  # noqa: E402
from src.state import Paper  # noqa: E402

PAPER = Paper(title="Training Compute-Optimal Large Language Models", abstract="", year=2022,
              citation_count=0, paper_id="x", authors=["Jordan Hoffmann"], doi="10.48550/arXiv.2203.15556",
              pdf_url="https://arxiv.org/pdf/2203.15556")
ANSWER = ("For compute-optimal training, model size and the number of training tokens should be scaled "
          "equally [Hoffmann et al., 2022]. Chinchilla has 70B parameters and was trained on 1.4 trillion tokens "
          "[Hoffmann et al., 2022]. The paper shows that larger models always need fewer training tokens "
          "[Hoffmann et al., 2022].")
LINKS = {"Hoffmann et al., 2022": "P1"}

t = time.time()
text = verify.fulltext(PAPER.pdf_url)
print(f"full text: {len(text or '')} characters in {time.time() - t:.1f} s")

t = time.time()
rows = verify.support_check(ANSWER, LINKS, [PAPER])
print(f"support check: {len(rows)} rows in {time.time() - t:.1f} s")
for r in rows:
    print(f"- [{r['verdict']}] sim={r['similarity']} via {r['source']}: {r['sentence'][:70]}")
    print(f"    passage: {r['passage'][:160]}")

t = time.time()
stance = verify.citation_stance([PAPER], [0])
print(f"citation stance in {time.time() - t:.1f} s: " +
      str({k: v for k, v in (stance.get(0) or {}).items() if k != 'examples'}))
for e in (stance.get(0) or {}).get("examples", [])[:4]:
    print(f"    {e['stance']} ({e['year']}): {e['text'][:150]}")
