"""Embedding provider interface.

Providers are swappable and their identity is recorded per vector, so changing
model invalidates exactly the rows it should. `model_id` must change whenever
the numbers would change -- a different checkpoint, a different pooling, a
different prompt prefix.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class EmbeddingProvider(Protocol):
    model_id: str  # stored in embeddings.model; changing it forces a rebuild
    dim: int
    # How much this provider's ranking is worth in RRF, relative to BM25's 1.0.
    # Model strength is not uniform, so the fusion weight belongs to the model
    # rather than being one global constant tuned to whichever was current.
    default_weight: float

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """(n, dim) float32. Order matches the input."""

    def embed_query(self, text: str) -> np.ndarray:
        """(dim,) float32. Separate from documents because retrieval models are
        often asymmetric -- they expect a prefix or a different pooling."""


def embed_input(path: str, qualname: str, text: str) -> str:
    """What actually gets embedded.

    Must stay byte-identical to the inputs of `chunker.content_sha`, because
    that hash is the cache key for the vector this produces. Path and qualname
    are included deliberately: "this lives in billing/webhooks/stripe.py" is
    real signal and costs almost nothing.
    """
    return f"{path}\n{qualname}\n{text}"


def normalize(mat: np.ndarray) -> np.ndarray:
    """L2-normalize rows so cosine similarity is a plain dot product."""
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        norm = np.linalg.norm(mat)
        return mat / norm if norm else mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    return mat / norms
