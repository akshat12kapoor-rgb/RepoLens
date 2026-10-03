"""Batch embedding with a content-addressed cache.

Work is keyed by `chunks.content_sha`, not by chunk id, which buys two things:
a chunk whose text survives an edit to the file around it is never re-embedded,
and code duplicated across files is embedded once and shared by every chunk
that contains it.

Each batch commits on its own, so an interrupted run resumes where it stopped
rather than starting over.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from repolens.core.embed.base import EmbeddingProvider, embed_input
from repolens.core.store.db import Store
from repolens.core.store.vectors import pack

BATCH = 256

Progress = Callable[[int, int], None]


@dataclass
class EmbedStats:
    chunks: int = 0
    already_cached: int = 0
    embedded: int = 0
    pruned: int = 0
    elapsed_s: float = 0.0

    def line(self) -> str:
        return (
            f"{self.embedded} embedded · {self.already_cached} reused from cache · "
            f"{self.pruned} pruned · {self.elapsed_s:.2f}s"
        )


def pending(store: Store, repo_id: int, model: str) -> list[tuple[str, str]]:
    """(content_sha, text_to_embed) for chunks with no vector under this model.

    Grouping by content_sha is safe because the hash covers exactly the inputs
    below -- two chunks sharing a hash have identical embedding input.
    """
    rows = store.conn.execute(
        "SELECT c.content_sha, f.path, COALESCE(s.qualname, ''), c.text "
        "FROM chunks c "
        "JOIN files f ON f.id = c.file_id "
        "LEFT JOIN symbols s ON s.id = c.symbol_id "
        "WHERE f.repo_id = ? AND NOT EXISTS ("
        "  SELECT 1 FROM embeddings e "
        "  WHERE e.content_sha = c.content_sha AND e.model = ?) "
        "GROUP BY c.content_sha",
        (repo_id, model),
    ).fetchall()
    return [(r[0], embed_input(r[1], r[2], r[3])) for r in rows]


def embed_repo(
    store: Store,
    repo_id: int,
    provider: EmbeddingProvider,
    progress: Progress | None = None,
) -> EmbedStats:
    started = time.perf_counter()
    stats = EmbedStats()

    stats.chunks = store.conn.execute(
        "SELECT COUNT(*) FROM chunks c JOIN files f ON f.id = c.file_id "
        "WHERE f.repo_id = ?",
        (repo_id,),
    ).fetchone()[0]

    work = pending(store, repo_id, provider.model_id)
    distinct = store.conn.execute(
        "SELECT COUNT(DISTINCT c.content_sha) FROM chunks c "
        "JOIN files f ON f.id = c.file_id WHERE f.repo_id = ?",
        (repo_id,),
    ).fetchone()[0]
    stats.already_cached = distinct - len(work)

    for start in range(0, len(work), BATCH):
        batch = work[start : start + BATCH]
        vectors = provider.embed_documents([text for _, text in batch])
        with store.transaction():
            store.conn.executemany(
                "INSERT INTO embeddings(content_sha, model, dim, vec) "
                "VALUES (?,?,?,?) ON CONFLICT(content_sha, model) DO UPDATE SET "
                "dim = excluded.dim, vec = excluded.vec",
                [
                    (sha, provider.model_id, provider.dim, pack(vectors[i]))
                    for i, (sha, _) in enumerate(batch)
                ],
            )
        stats.embedded += len(batch)
        if progress:
            progress(stats.embedded, len(work))

    stats.pruned = prune(store)
    stats.elapsed_s = time.perf_counter() - started
    return stats


def prune(store: Store) -> int:
    """Drop vectors for content that no longer exists in any chunk.

    Without this the cache grows monotonically: every edit strands the vector
    for the text it replaced.
    """
    cur = store.conn.execute(
        "DELETE FROM embeddings WHERE content_sha NOT IN (SELECT content_sha FROM chunks)"
    )
    return cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
