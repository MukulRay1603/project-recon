"""Embedding backend selection and cosine helper. No model is loaded."""
import numpy as np
import pytest

from src import embeddings


def test_cosine_to_query_matches_definition():
    q = np.array([1.0, 0.0])
    m = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0], [0.0, 0.0]])
    out = embeddings.cosine_to_query(q, m)
    assert np.allclose(out, [1.0, 0.0, 2 ** -0.5, 0.0])


def test_backend_choice(monkeypatch):
    monkeypatch.setenv("RECON_EMBEDDER", "sentence-transformers")
    assert embeddings._choose() is embeddings._SentenceTransformers
    monkeypatch.setenv("RECON_EMBEDDER", "bogus")
    with pytest.raises(ValueError):
        embeddings._choose()
