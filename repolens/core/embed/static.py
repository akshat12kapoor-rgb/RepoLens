"""Static (model2vec) embeddings -- the local-first default.

A distilled sentence-transformer reduced to a lookup table: inference is a
token-id gather plus a mean, so it runs on numpy alone with no torch, no GPU
and no per-query network call. That fits the project's constraint better than
a hosted API does, and it is the difference between "semantic search works
offline" and "semantic search needs a key".

The trade is real -- a full transformer resolves word order and long-range
context that a static model averages away -- so `voyage-code-3` stays the
recommended provider when a key is available. The `model_id` distinguishes
them, so switching re-embeds rather than silently mixing vector spaces.
"""

from __future__ import annotations

import numpy as np

from repolens.core.embed.base import normalize

DEFAULT_MODEL = "minishlab/potion-retrieval-32M"
MAX_INPUT_CHARS = 8000  # a chunk at the token ceiling fits well inside this


class StaticEmbeddings:
    # A static model is a genuinely weaker signal than a transformer: at
    # equal weight it injects more noise than it resolves. Measured on the
    # Flask suite, fusion MRR is 0.708 at 1.0 and 0.850 across 0.25-0.4.
    default_weight = 0.3

    def __init__(self, model_name: str = DEFAULT_MODEL):
        try:
            from model2vec import StaticModel
        except ImportError as exc:  # pragma: no cover - depends on install extras
            raise RuntimeError(
                "static embeddings need model2vec: pip install 'repolens[local]'"
            ) from exc
        self._model = StaticModel.from_pretrained(model_name)
        self.model_id = f"model2vec/{model_name.split('/')[-1]}"
        self.dim = int(self._model.dim)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        clipped = [t[:MAX_INPUT_CHARS] for t in texts]
        return normalize(np.asarray(self._model.encode(clipped)))

    def embed_query(self, text: str) -> np.ndarray:
        return normalize(np.asarray(self._model.encode([text[:MAX_INPUT_CHARS]]))[0])
