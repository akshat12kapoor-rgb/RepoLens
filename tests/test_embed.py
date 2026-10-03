"""Embedding cache and vector store.

Uses the hashing provider throughout: CI must not need an API key or a model
download, and every property here is about the plumbing, not the model.
"""

from __future__ import annotations

import numpy as np
import pytest

from repolens.core.embed.base import embed_input
from repolens.core.embed.hashing import HashingEmbeddings
from repolens.core.embed.pipeline import embed_repo, pending, prune
from repolens.core.indexer.chunker import content_sha
from repolens.core.store.vectors import VectorIndex, pack, unpack


@pytest.fixture
def provider():
    return HashingEmbeddings(dim=64)


def test_embed_input_matches_the_cache_key_inputs():
    """content_sha is the cache key for the vector embed_input produces. If the
    two ever cover different fields, edits silently reuse stale vectors."""
    args = ("pkg/a.py", "pkg.a.f", "def f():\n    return 1")
    assert embed_input(*args) == f"{args[0]}\n{args[1]}\n{args[2]}"
    assert content_sha(*args) != content_sha(args[0], args[1], "def f():\n    return 2")
    assert content_sha(*args) != content_sha("pkg/b.py", args[1], args[2])


def test_vectors_are_unit_length_and_survive_float16(provider):
    vecs = provider.embed_documents(["def parse(x)", "class Loader", "hash a file"])
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    restored = unpack(pack(vecs[0]), provider.dim)
    assert float(restored @ vecs[0]) > 0.999


def test_vector_index_ranks_and_scopes(provider):
    docs = ["parse the configuration file", "compute a sha256 digest", "render a template"]
    index = VectorIndex(np.array([7, 8, 9]), provider.embed_documents(docs))
    top = index.search(provider.embed_query("parse configuration"), 2)
    assert top[0][0] == 7
    scoped = index.search(provider.embed_query("parse configuration"), 2, allowed={8, 9})
    assert {cid for cid, _ in scoped} == {8, 9}
    assert index.search(provider.embed_query("anything"), 0) == []


def test_empty_index_is_safe(provider):
    empty = VectorIndex(np.zeros(0, dtype=np.int64), np.zeros((0, provider.dim), np.float32))
    assert len(empty) == 0
    assert empty.search(provider.embed_query("x"), 5) == []


def test_embedding_is_cached_across_runs(repo, store, index, provider):
    repo.write("a.py", "def alpha():\n    return 1\n")
    repo.write("b.py", "def beta():\n    return 2\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))

    first = embed_repo(store, repo_id, provider)
    assert first.embedded > 0 and first.already_cached == 0

    second = embed_repo(store, repo_id, provider)
    assert second.embedded == 0
    assert second.already_cached == first.embedded


def test_editing_one_file_re_embeds_only_what_changed(repo, store, index, provider):
    repo.write("a.py", "def alpha():\n    return 1\n")
    repo.write("b.py", "def beta():\n    return 2\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))
    embed_repo(store, repo_id, provider)

    repo.write("a.py", "def alpha():\n    return 99\n")
    repo.touch_future("a.py", 3600)
    index()

    todo = pending(store, repo_id, provider.model_id)
    assert len(todo) == 1, "only the edited chunk should need a new vector"
    assert "99" in todo[0][1]


def test_prune_drops_vectors_for_deleted_content(repo, store, index, provider):
    repo.write("a.py", "def doomed():\n    return 1\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))
    embed_repo(store, repo_id, provider)
    before = store.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    assert before > 0

    (repo.root / "a.py").unlink()
    index()
    assert prune(store) > 0
    assert store.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 0


def test_switching_provider_invalidates_nothing_but_re_embeds(repo, store, index):
    repo.write("a.py", "def alpha():\n    return 1\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))
    small, large = HashingEmbeddings(dim=32), HashingEmbeddings(dim=64)
    large.model_id = "hashing-v2"  # a different model must not reuse v1 vectors

    embed_repo(store, repo_id, small)
    stats = embed_repo(store, repo_id, large)
    assert stats.embedded > 0
    models = {
        r[0] for r in store.conn.execute("SELECT DISTINCT model FROM embeddings")
    }
    assert models == {"hashing-v1", "hashing-v2"}
