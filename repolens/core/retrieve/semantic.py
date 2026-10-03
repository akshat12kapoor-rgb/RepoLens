"""Dense retrieval over the chunk vectors."""

from __future__ import annotations

import sqlite3

from repolens.core.embed.base import EmbeddingProvider
from repolens.core.store.vectors import VectorIndex

# Loading 200k vectors costs ~200 ms; a CLI run does it once, but a server
# would do it per request. Keyed by row count so the index rebuilds itself the
# moment new embeddings land, without an explicit invalidation call.
_cache: dict[tuple[int, int, str], tuple[int, VectorIndex]] = {}


def _vector_count(conn: sqlite3.Connection, model: str) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM embeddings WHERE model = ?", (model,)
    ).fetchone()[0]


def get_index(
    conn: sqlite3.Connection, repo_id: int, provider: EmbeddingProvider
) -> VectorIndex:
    key = (id(conn), repo_id, provider.model_id)
    count = _vector_count(conn, provider.model_id)
    cached = _cache.get(key)
    if cached is not None and cached[0] == count:
        return cached[1]
    index = VectorIndex.load(conn, repo_id, provider.model_id, provider.dim)
    _cache[key] = (count, index)
    return index


def search(
    conn: sqlite3.Connection,
    repo_id: int,
    query: str,
    k: int,
    provider: EmbeddingProvider,
) -> list[int]:
    index = get_index(conn, repo_id, provider)
    if len(index) == 0:
        return []
    return [chunk_id for chunk_id, _ in index.search(provider.embed_query(query), k)]


def clear_cache() -> None:
    _cache.clear()
