"""Reciprocal Rank Fusion.

score(d) = sum over retrievers of 1 / (K + rank(d))

Chosen over a tuned `alpha*bm25 + beta*cosine` blend for two reasons: BM25 and
cosine are not on comparable scales, so any blend needs per-corpus
normalisation that amounts to overfitting; and RRF degrades gracefully -- a
retriever that returns garbage contributes small reciprocals rather than
swamping the sum with large scores.

K=60 is the value from the original RRF paper and is not sensitive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

K = 60


@dataclass
class Fused:
    id: int
    score: float
    ranks: dict[str, int] = field(default_factory=dict)


def rrf(
    rankings: dict[str, list[int]],
    *,
    weights: dict[str, float] | None = None,
    k: int = K,
) -> list[Fused]:
    weights = weights or {}
    out: dict[int, Fused] = {}
    for source, ids in rankings.items():
        weight = weights.get(source, 1.0)
        for rank, doc_id in enumerate(ids, start=1):
            entry = out.get(doc_id)
            if entry is None:
                entry = out[doc_id] = Fused(id=doc_id, score=0.0)
            entry.score += weight / (k + rank)
            entry.ranks[source] = rank
    # Ties broken by best single-retriever rank, so the ordering is stable
    # rather than dependent on dict insertion order.
    return sorted(
        out.values(), key=lambda f: (-f.score, min(f.ranks.values()), f.id)
    )
