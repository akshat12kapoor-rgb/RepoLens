"""Hybrid retrieval.

Three retrievers run over the same query and are fused with RRF. Each returns
`depth` candidates -- deeper than the final `limit`, because fusion can only
promote a document that at least one retriever surfaced.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from repolens.core.embed.base import EmbeddingProvider
from repolens.core.retrieve import expand, lexical, semantic
from repolens.core.retrieve.fusion import rrf
from repolens.core.retrieve.query import terms as query_terms
from repolens.core.store.db import Store

MODES = ("hybrid", "lexical", "semantic")
DEFAULT_DEPTH = 100

# Test files repeat the vocabulary of the code they exercise, so they compete
# strongly on every lexical query. For "how does X work" the implementation is
# almost always the better answer -- but "how is X tested" is a real question,
# so this is a prior on the fused score, not a filter.
# Measured on the Flask suite: MRR 0.850 -> 0.950. The effect is flat from 0.2
# to 0.8, so this takes the gentlest value that captures all of it (which also
# scores best on precision@10) rather than the largest that fits.
TEST_PRIOR = 0.8
TEST_QUERY_WORDS = frozenset(
    {"test", "tests", "testing", "tested", "spec", "fixture", "fixtures",
     "mock", "mocked", "coverage", "assert", "assertion"}
)


def _query_is_about_tests(query: str) -> bool:
    return bool(set(query_terms(query)) & TEST_QUERY_WORDS)


@dataclass
class Hit:
    chunk_id: int
    path: str
    start_line: int
    end_line: int
    label: str
    qualname: str | None
    n_tokens: int
    score: float
    ranks: dict[str, int] = field(default_factory=dict)
    text: str | None = None

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


@dataclass
class SearchResult:
    hits: list[Hit]
    channels: dict[str, int]  # retriever -> candidates contributed
    mode: str
    degraded: str | None = None  # why a channel was unavailable


def search(
    store: Store,
    repo_id: int,
    query: str,
    *,
    mode: str = "hybrid",
    limit: int = 20,
    depth: int = DEFAULT_DEPTH,
    provider: EmbeddingProvider | None = None,
    weights: dict[str, float] | None = None,
    demote_tests: bool = True,
    expand_graph: bool = False,
    with_text: bool = False,
) -> SearchResult:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    conn = store.conn
    rankings: dict[str, list[int]] = {}
    degraded = None

    if mode in ("hybrid", "lexical"):
        rankings["chunk_bm25"] = lexical.search_chunks(conn, repo_id, query, depth)
        rankings["symbol_bm25"] = lexical.search_symbols(conn, repo_id, query, depth)

    if mode in ("hybrid", "semantic"):
        if provider is None:
            degraded = "semantic channel skipped: no embedding provider given"
        else:
            hits = semantic.search(conn, repo_id, query, depth, provider)
            if not hits and len(semantic.get_index(conn, repo_id, provider)) == 0:
                degraded = (
                    f"no embeddings for {provider.model_id} — run `repolens embed`"
                )
            rankings["vector"] = hits

    if weights is None:
        weights = {"vector": getattr(provider, "default_weight", 1.0)} if provider else {}
    weights.setdefault("neighbour", expand.DEFAULT_WEIGHT)
    fused = rrf({k: v for k, v in rankings.items() if v}, weights=weights)

    if expand_graph and fused:
        # Seeded from the fused ranking, so expansion follows the consensus of
        # all channels rather than one retriever's opinion.
        rankings["neighbour"] = expand.search(
            conn, repo_id, query, [f.id for f in fused], depth // 2, provider
        )
        if rankings["neighbour"]:
            fused = rrf({k: v for k, v in rankings.items() if v}, weights=weights)

    if demote_tests and fused and not _query_is_about_tests(query):
        fused = _apply_test_prior(store, fused)

    return SearchResult(
        hits=_hydrate(store, fused[:limit], with_text=with_text),
        channels={k: len(v) for k, v in rankings.items()},
        mode=mode,
        degraded=degraded,
    )


def _apply_test_prior(store: Store, fused):
    """Re-score, don't filter: a test can still win if nothing else is close."""
    ids = [f.id for f in fused]
    placeholders = ",".join("?" * len(ids))
    is_test = {
        int(r[0])
        for r in store.conn.execute(
            f"SELECT c.id FROM chunks c JOIN files f ON f.id = c.file_id "
            f"WHERE c.id IN ({placeholders}) AND f.is_test = 1",
            ids,
        )
    }
    if not is_test:
        return fused
    for f in fused:
        if f.id in is_test:
            f.score *= TEST_PRIOR
    return sorted(fused, key=lambda f: (-f.score, min(f.ranks.values()), f.id))


def _hydrate(store: Store, fused, *, with_text: bool) -> list[Hit]:
    if not fused:
        return []
    ids = [f.id for f in fused]
    placeholders = ",".join("?" * len(ids))
    rows = {
        r["id"]: r
        for r in store.conn.execute(
            f"SELECT c.id, c.start_line, c.end_line, c.label, c.n_tokens, c.text, "
            f"f.path, s.qualname FROM chunks c "
            f"JOIN files f ON f.id = c.file_id "
            f"LEFT JOIN symbols s ON s.id = c.symbol_id "
            f"WHERE c.id IN ({placeholders})",
            ids,
        )
    }
    out: list[Hit] = []
    for f in fused:
        r = rows.get(f.id)
        if r is None:  # deleted between retrieval and hydration
            continue
        out.append(
            Hit(
                chunk_id=f.id,
                path=r["path"],
                start_line=r["start_line"],
                end_line=r["end_line"],
                label=r["label"] or "",
                qualname=r["qualname"],
                n_tokens=r["n_tokens"],
                score=f.score,
                ranks=f.ranks,
                text=r["text"] if with_text else None,
            )
        )
    return out
