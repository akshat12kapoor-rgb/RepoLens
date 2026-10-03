"""Graph expansion: retrieve the neighbours of what matched.

The explanation of a behaviour is often not in the file that lexically matches
the question -- it is one import edge away, in the caller that decides when to
invoke it or the config that parameterises it. Neither BM25 nor embeddings can
reach that file, because the question's vocabulary is not in it.

So the top matches are treated as seeds, their one-hop import neighbours are
collected, and those files' chunks are re-ranked against the query. The result
joins fusion as its own channel at reduced weight: a neighbour is corroborating
context, not a direct answer.
"""

from __future__ import annotations

import sqlite3

from repolens.core.analyze.imports import DERIVED
from repolens.core.embed.base import EmbeddingProvider
from repolens.core.retrieve import semantic

SEED_FILES = 10
DEFAULT_WEIGHT = 0.4


def neighbours(conn: sqlite3.Connection, file_ids: list[int]) -> set[int]:
    """One hop in either direction.

    Both directions matter and for different reasons: what a file imports
    explains how it works, and what imports it explains what it is for.
    """
    if not file_ids:
        return set()
    marks = ",".join("?" * len(file_ids))
    rows = conn.execute(
        f"SELECT dst_file AS other FROM edges "
        f"WHERE kind = ? AND src_file IN ({marks}) AND dst_file IS NOT NULL "
        f"UNION "
        f"SELECT src_file AS other FROM edges "
        f"WHERE kind = ? AND dst_file IN ({marks})",
        [DERIVED, *file_ids, DERIVED, *file_ids],
    )
    return {int(r[0]) for r in rows} - set(file_ids)


def seed_files(conn: sqlite3.Connection, chunk_ids: list[int], limit: int) -> list[int]:
    if not chunk_ids:
        return []
    marks = ",".join("?" * len(chunk_ids))
    rows = conn.execute(
        f"SELECT DISTINCT file_id FROM chunks WHERE id IN ({marks})", chunk_ids
    ).fetchall()
    return [int(r[0]) for r in rows][:limit]


def search(
    conn: sqlite3.Connection,
    repo_id: int,
    query: str,
    fused_chunk_ids: list[int],
    k: int,
    provider: EmbeddingProvider | None,
) -> list[int]:
    """Best chunks from files adjacent to the current top results."""
    if provider is None or not fused_chunk_ids:
        return []
    seeds = seed_files(conn, fused_chunk_ids[:SEED_FILES * 3], SEED_FILES)
    hops = neighbours(conn, seeds)
    if not hops:
        return []

    marks = ",".join("?" * len(hops))
    candidates = {
        int(r[0])
        for r in conn.execute(
            f"SELECT id FROM chunks WHERE file_id IN ({marks})", list(hops)
        )
    } - set(fused_chunk_ids)
    if not candidates:
        return []

    index = semantic.get_index(conn, repo_id, provider)
    if len(index) == 0:
        return []
    return [
        cid
        for cid, _ in index.search(provider.embed_query(query), k, allowed=candidates)
    ]
