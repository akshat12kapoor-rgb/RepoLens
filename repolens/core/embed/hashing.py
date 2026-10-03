"""Deterministic pseudo-embeddings.

Not a real model: a hashed bag of identifier tokens projected onto a fixed
random basis. It exists so the vector store, the cache and the fusion layer can
be tested without a network call or a model download, and so a smoke test of
the whole pipeline is always possible.
"""

from __future__ import annotations

import hashlib

import numpy as np

from repolens.core.embed.base import normalize
from repolens.core.identifiers import split_identifier


class HashingEmbeddings:
    model_id = "hashing-v1"
    # Not a real model: contributes nothing to fusion by default.
    default_weight = 0.0

    def __init__(self, dim: int = 128):
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in split_identifier(text.lower()) or [""]:
            h = hashlib.blake2b(token.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if h[4] & 1 else -1.0
            vec[idx] += sign
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return normalize(self._vector(text))
