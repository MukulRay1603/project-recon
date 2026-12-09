"""Sentence embeddings for ranking papers by similarity to the question.

Two backends run the same model, all-MiniLM-L6-v2:

  fastembed              ONNX Runtime, no PyTorch. The default: it keeps the
                         server small enough for free 512 MB hosts.
  sentence-transformers  PyTorch. Used if fastembed is not installed, or when
                         RECON_EMBEDDER=sentence-transformers. Note that
                         fastembed pins huggingface-hub below 2.0 while recent
                         transformers needs 2.4 or newer, so install one
                         backend per environment.

Measured: both backends gave identical vectors on 33 texts, and the process
used 228 MB after loading the model with fastembed against 592 MB with
PyTorch.

Both return L2-normalised vectors, so cosine similarity is a dot product.
"""
from __future__ import annotations

import logging
import os
import threading

import numpy as np

logger = logging.getLogger(__name__)

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class _FastEmbed:
    name = "fastembed"

    def __init__(self):
        from fastembed import TextEmbedding

        cache = os.getenv("FASTEMBED_CACHE_PATH")  # optional; fastembed has its own default
        self._model = TextEmbedding(model_name=MODEL, cache_dir=cache, threads=1)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(list(self._model.embed(list(texts), batch_size=16)), dtype=np.float32)


class _SentenceTransformers:
    name = "sentence-transformers"

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(MODEL)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(list(texts), normalize_embeddings=True), dtype=np.float32)


_embedder = None
_lock = threading.Lock()


def _choose():
    wanted = os.getenv("RECON_EMBEDDER", "").strip().lower()
    if wanted == "sentence-transformers":
        return _SentenceTransformers
    if wanted in ("", "fastembed"):
        try:
            import fastembed  # noqa: F401
            return _FastEmbed
        except ImportError:
            if wanted == "fastembed":
                raise
            return _SentenceTransformers
    raise ValueError(f"RECON_EMBEDDER must be fastembed or sentence-transformers, not {wanted!r}")


def get_embedder():
    """Load the model once per process (thread-safe)."""
    global _embedder
    with _lock:
        if _embedder is None:
            cls = _choose()
            _embedder = cls()
            logger.info(f"Embedding backend: {cls.name}")
    return _embedder


def cosine_to_query(query_vec: np.ndarray, vecs: np.ndarray) -> np.ndarray:
    """Cosine similarity of each row of `vecs` to the single query vector."""
    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    m = np.asarray(vecs, dtype=np.float32).reshape(len(vecs), -1)
    denom = np.linalg.norm(m, axis=1) * (np.linalg.norm(q) or 1.0)
    denom[denom == 0] = 1.0
    return (m @ q) / denom
