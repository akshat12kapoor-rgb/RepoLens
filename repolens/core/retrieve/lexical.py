"""BM25 retrieval over the two full-text indexes.

Two channels, not one. The chunk index is stemmed English over whole bodies and
carries prose-shaped questions; the symbol index is identifier-tokenized and
carries "where is X defined", which is exactly where embeddings are weakest.
They are fused separately so one cannot drown the other.
"""

from __future__ import annotations

import sqlite3

from repolens.core.retrieve.query import fts_match


def search_chunks(conn: sqlite3.Connection, repo_id: int, query: str, k: int) -> list[int]:
    match = fts_match(query)
    if not match:
        return []
    rows = conn.execute(
        "SELECT c.id FROM fts_chunks "
        "JOIN chunks c ON c.id = fts_chunks.rowid "
        "JOIN files f ON f.id = c.file_id "
        "WHERE fts_chunks MATCH ? AND f.repo_id = ? "
        "ORDER BY bm25(fts_chunks) LIMIT ?",
        (match, repo_id, k),
    ).fetchall()
    return [int(r[0]) for r in rows]


def search_symbols(conn: sqlite3.Connection, repo_id: int, query: str, k: int) -> list[int]:
    """Rank symbols, then map each to the chunk that contains its declaration.

    The symbols are ranked and truncated *before* the join, so one symbol in a
    heavily-chunked file cannot crowd out the rest of the results.
    """
    match = fts_match(query)
    if not match:
        return []
    rows = conn.execute(
        "WITH hits AS ("
        "  SELECT fts_symbols.rowid AS sym_id, bm25(fts_symbols, 4.0, 2.0, 1.0, 3.0) AS rank"
        "  FROM fts_symbols WHERE fts_symbols MATCH ? ORDER BY rank LIMIT ?"
        ") "
        "SELECT c.id, h.rank FROM hits h "
        "JOIN symbols s ON s.id = h.sym_id "
        "JOIN files f ON f.id = s.file_id AND f.repo_id = ? "
        "JOIN chunks c ON c.file_id = s.file_id "
        "  AND c.start_line <= s.start_line AND c.end_line >= s.start_line "
        "ORDER BY h.rank",
        (match, k, repo_id),
    ).fetchall()
    return list(dict.fromkeys(int(r[0]) for r in rows))[:k]
