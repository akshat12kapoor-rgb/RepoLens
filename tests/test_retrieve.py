"""Query preparation, fusion, and the hybrid search path."""

from __future__ import annotations

import pytest

from repolens.core.embed.hashing import HashingEmbeddings
from repolens.core.embed.pipeline import embed_repo
from repolens.core.retrieve import semantic
from repolens.core.retrieve.fusion import K, rrf
from repolens.core.retrieve.query import fts_match, terms
from repolens.core.retrieve.search import search


@pytest.fixture
def provider():
    return HashingEmbeddings(dim=64)


@pytest.fixture(autouse=True)
def _clear_vector_cache():
    semantic.clear_cache()
    yield
    semantic.clear_cache()


# -- query preparation --------------------------------------------------------


def test_terms_split_identifiers_and_drop_stopwords():
    got = terms("Where is the parseConfig helper?")
    assert "parseconfig" in got and "parse" in got and "config" in got
    assert "is" not in got and "the" not in got


def test_domain_words_that_look_like_stopwords_are_kept():
    got = terms("what type does the test config class return")
    for word in ("type", "test", "config", "class", "return"):
        assert word in got, word


def test_fts_syntax_in_a_query_cannot_escape_into_the_match_expression():
    for hostile in ['foo" OR bar', "NEAR(a b)", 'x* AND "y', "a:b:c", "-- drop"]:
        match = fts_match(hostile)
        # Every term is quoted; the only bare operator is the OR we inserted.
        assert all(part.startswith('"') and part.endswith('"')
                   for part in match.split(" OR ") if part)


def test_empty_query_yields_no_match_expression():
    assert fts_match("   ?? the is of  ") == ""


# -- fusion -------------------------------------------------------------------


def test_rrf_scores_match_the_definition():
    fused = rrf({"a": [10, 20], "b": [20]})
    by_id = {f.id: f for f in fused}
    assert by_id[20].score == pytest.approx(1 / (K + 2) + 1 / (K + 1))
    assert by_id[10].score == pytest.approx(1 / (K + 1))
    assert fused[0].id == 20, "agreement across retrievers should win"


def test_rrf_weight_of_zero_silences_a_channel():
    fused = rrf({"good": [1, 2], "noise": [99]}, weights={"noise": 0.0})
    assert [f.id for f in fused][:2] == [1, 2]
    assert next(f for f in fused if f.id == 99).score == 0.0


def test_rrf_is_deterministic_regardless_of_channel_order():
    a = rrf({"x": [1, 2, 3], "y": [3, 2, 1]})
    b = rrf({"y": [3, 2, 1], "x": [1, 2, 3]})
    assert [f.id for f in a] == [f.id for f in b]


# -- end to end ---------------------------------------------------------------


@pytest.fixture
def searchable(repo, store, index, provider):
    repo.write("src/config.py", '''
        import os

        def load_settings(path):
            """Read configuration values from a JSON file on disk."""
            return os.path.exists(path)
    ''')
    repo.write("src/hashing.py", '''
        import hashlib

        def digest_file(path):
            """Compute the SHA256 digest of a file."""
            return hashlib.sha256(path).hexdigest()
    ''')
    repo.write("tests/test_config.py", '''
        from src.config import load_settings

        def test_load_settings(tmp_path):
            assert load_settings(tmp_path) is not None
    ''')
    index()
    repo_id = store.upsert_repo(str(repo.root))
    embed_repo(store, repo_id, provider)
    return store, repo_id


def test_lexical_mode_finds_by_identifier(searchable, provider):
    store, repo_id = searchable
    result = search(store, repo_id, "load_settings", mode="lexical", limit=5)
    assert result.hits
    assert any(h.path == "src/config.py" for h in result.hits)
    assert "vector" not in result.channels


def test_hybrid_runs_every_channel(searchable, provider):
    store, repo_id = searchable
    result = search(store, repo_id, "load settings", mode="hybrid",
                    limit=5, provider=provider)
    assert set(result.channels) == {"chunk_bm25", "symbol_bm25", "vector"}
    assert result.degraded is None


def test_semantic_without_embeddings_degrades_with_an_explanation(repo, store, index, provider):
    repo.write("a.py", "def alpha():\n    return 1\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))
    result = search(store, repo_id, "alpha", mode="semantic",
                    limit=5, provider=provider)
    assert result.hits == []
    assert result.degraded and "repolens embed" in result.degraded


def test_source_outranks_tests_for_an_implementation_question(searchable, provider):
    store, repo_id = searchable
    result = search(store, repo_id, "load settings from a file", mode="hybrid",
                    limit=5, provider=provider)
    paths = [h.path for h in result.hits]
    assert paths[0] == "src/config.py"


def test_a_question_about_tests_keeps_test_files_eligible(searchable, provider):
    store, repo_id = searchable
    result = search(store, repo_id, "test for load_settings", mode="hybrid",
                    limit=5, provider=provider)
    assert any(h.path.startswith("tests/") for h in result.hits)


def test_hits_carry_a_usable_citation(searchable, provider):
    store, repo_id = searchable
    hit = search(store, repo_id, "digest_file", mode="lexical", limit=1).hits[0]
    assert hit.citation == f"{hit.path}:{hit.start_line}-{hit.end_line}"
    assert hit.start_line >= 1 and hit.end_line >= hit.start_line


def test_with_text_returns_the_exact_indexed_span(searchable, provider):
    store, repo_id = searchable
    hit = search(store, repo_id, "digest_file", mode="lexical", limit=1,
                 with_text=True).hits[0]
    on_disk = (store.conn.execute(
        "SELECT text FROM chunks WHERE id = ?", (hit.chunk_id,)
    ).fetchone()[0])
    assert hit.text == on_disk


def test_unknown_mode_is_rejected(searchable):
    store, repo_id = searchable
    with pytest.raises(ValueError):
        search(store, repo_id, "x", mode="magic")
