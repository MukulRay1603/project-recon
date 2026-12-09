"""Download and load the embedding model ahead of time (Docker build, first deploy)."""
from src.embeddings import get_embedder

e = get_embedder()
e.encode(["warm up"])
print(f"Embedding model ready ({e.name}).")
