"""Provider selection.

`auto` prefers a hosted code-tuned model when a key is present, falls back to
the local static model, and finally to the deterministic hashing stub so that
the pipeline is always runnable -- including in CI, where neither a key nor a
model download should be required.
"""

from __future__ import annotations

import os

from repolens.core.embed.base import EmbeddingProvider

PROVIDERS = ("voyage", "static", "hashing")


def get_provider(name: str = "auto") -> EmbeddingProvider:
    if name == "auto":
        for candidate in PROVIDERS:
            try:
                return get_provider(candidate)
            except Exception:
                continue
        raise RuntimeError("no embedding provider available")

    if name == "voyage":
        from repolens.core.embed.voyage import VoyageEmbeddings

        return VoyageEmbeddings()
    if name == "static":
        if os.environ.get("REPOLENS_NO_DOWNLOAD"):
            raise RuntimeError("downloads disabled")
        from repolens.core.embed.static import StaticEmbeddings

        return StaticEmbeddings()
    if name == "hashing":
        from repolens.core.embed.hashing import HashingEmbeddings

        return HashingEmbeddings()
    raise ValueError(f"unknown embedding provider: {name}")
