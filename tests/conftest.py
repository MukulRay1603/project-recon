import os
import sys
import tempfile

# Make `import src...` work when pytest is run from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Keep the on-disk API cache out of the repo during tests.
os.environ.setdefault("RECON_CACHE_DIR", tempfile.mkdtemp(prefix="recon-test-cache-"))
os.environ.setdefault("RECON_WARMUP", "0")  # /health must not load the embedding model in tests

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_openalex_network(monkeypatch):
    """Unit tests never call OpenAlex; tests that need results patch search_openalex."""
    monkeypatch.setattr("src.openalex_utils._safe_get", lambda url, params: None)


@pytest.fixture(autouse=True)
def _no_embedding_model(request, monkeypatch):
    """Unit tests do not load the embedding model. Relevance ranking keeps the
    order and scores the fakes set, so pipeline tests stay deterministic;
    tests/test_relevance.py tests the real ranking with a fake embedder."""
    if request.module.__name__.endswith("test_relevance"):
        return

    def keep(papers, question, decay_config="linear", limit=None, floor=None):
        return sorted(papers, key=lambda p: p.hybrid_score, reverse=True)[: limit or 12]

    monkeypatch.setattr("src.relevance.rank", keep)
