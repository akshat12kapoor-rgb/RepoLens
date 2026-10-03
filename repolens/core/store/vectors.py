"""Vector search.

Brute-force cosine over a normalized float32 matrix. At the scale RepoLens
targets -- a 500k-LOC repo is ~200k chunks -- a single dense matmul is 10-30 ms,
which is faster than the round trip to any vector service and carries no extra
dependency or daemon.

`VectorIndex` is the seam: when a repo outgrows brute force, an ANN index drops
in behind this interface and nothing above it changes. The signal to switch is
`search` latency, not chunk count.
"""

from __future__ import annotations

import sqlite3

import numpy as np

from repolens.core.embed.base import normalize

STORAGE_DTYPE = np.float16  # halves the DB at a cost far below retrieval noise


def pack(vec: np.ndarray) -> bytes:
    return normalize(vec).astype(STORAGE_DTYPE).tobytes()


def unpack(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype=STORAGE_DTYPE, count=dim).astype(np.float32)


class VectorIndex:
    def __init__(self, ids: np.ndarray, matrix: np.ndarray):
        self.ids = ids
        self.matrix = matrix  # (n, dim) float32, rows L2-normalized

    def __len__(self) -> int:
        return int(self.ids.shape[0])

    @classmethod
    def load(
        cls, conn: sqlite3.Connection, repo_id: int, model: str, dim: int
    ) -> "VectorIndex":
        """Chunks sharing a content_sha share a vector -- duplicated code is
        embedded once and joins back to every chunk that contains it."""
        rows = conn.execute(
            "SELECT c.id, e.vec FROM chunks c "
            "JOIN files f ON f.id = c.file_id "
            "JOIN embeddings e ON e.content_sha = c.content_sha AND e.model = ? "
            "WHERE f.repo_id = ? ORDER BY c.id",
            (model, repo_id),
        ).fetchall()
        if not rows:
            return cls(np.zeros(0, dtype=np.int64), np.zeros((0, dim), dtype=np.float32))
        ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
        matrix = np.empty((len(rows), dim), dtype=np.float32)
        for i, r in enumerate(rows):
            matrix[i] = unpack(r[1], dim)
        return cls(ids, matrix)

    def search(
        self, query: np.ndarray, k: int, allowed: set[int] | None = None
    ) -> list[tuple[int, float]]:
        if len(self) == 0 or k <= 0:
            return []
        scores = self.matrix @ normalize(query)

        if allowed is not None:
            mask = np.isin(self.ids, np.fromiter(allowed, dtype=np.int64, count=len(allowed)))
            if not mask.any():
                return []
            scores = np.where(mask, scores, -np.inf)

        k = min(k, len(self))
        # argpartition finds the top k without sorting the other 200k rows.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [
            (int(self.ids[i]), float(scores[i]))
            for i in top
            if np.isfinite(scores[i])
        ]
