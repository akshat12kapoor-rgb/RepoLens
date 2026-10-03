"""Incrementality and index consistency.

The properties here are the ones that break silently: an index that quietly
retains a deleted file's text, or misses an edit, still answers questions --
just wrongly.
"""

from __future__ import annotations


def fts_chunk_hits(store, term: str) -> int:
    return store.conn.execute(
        "SELECT COUNT(*) FROM fts_chunks WHERE fts_chunks MATCH ?", (f'"{term}"',)
    ).fetchone()[0]


def fts_symbol_hits(store, term: str) -> int:
    return store.conn.execute(
        "SELECT COUNT(*) FROM fts_symbols WHERE fts_symbols MATCH ?", (f'"{term}"',)
    ).fetchone()[0]


def orphans(store) -> dict[str, int]:
    q = {
        "symbols": "SELECT COUNT(*) FROM symbols WHERE file_id NOT IN (SELECT id FROM files)",
        "chunks": "SELECT COUNT(*) FROM chunks WHERE file_id NOT IN (SELECT id FROM files)",
        "edges": "SELECT COUNT(*) FROM edges WHERE src_file NOT IN (SELECT id FROM files)",
        "fts_chunks": "SELECT (SELECT COUNT(*) FROM fts_chunks) - (SELECT COUNT(*) FROM chunks)",
        "fts_symbols": "SELECT (SELECT COUNT(*) FROM fts_symbols) - (SELECT COUNT(*) FROM symbols)",
    }
    return {k: store.conn.execute(v).fetchone()[0] for k, v in q.items()}


def test_first_run_indexes_everything(repo, store, index):
    repo.write("pkg/service.py", """
        import os

        def unique_marker_alpha():
            return os.getcwd()
    """)
    repo.write("README.md", "# Title\n\nSome prose.\n")

    stats = index()
    assert (stats.added, stats.modified, stats.deleted) == (2, 0, 0)
    counts = store.counts(store.upsert_repo(str(repo.root)))
    assert counts["files"] == 2 and counts["symbols"] == 1 and counts["chunks"] >= 2
    assert counts["edges"] == 1  # the `import os`
    assert fts_symbol_hits(store, "unique_marker_alpha") == 1


def test_second_run_skips_unchanged_files_without_reading_them(repo, index):
    repo.write("a.py", "def f():\n    return 1\n")
    repo.write("b.py", "def g():\n    return 2\n")
    index()
    repo.touch_future("a.py", -3600)  # push both safely before the race floor
    repo.touch_future("b.py", -3600)

    stats = index()
    assert stats.unchanged == 2
    assert (stats.added, stats.modified, stats.deleted) == (0, 0, 0)


def test_touched_but_unchanged_file_is_caught_by_the_hash_tier(repo, index):
    repo.write("a.py", "def f():\n    return 1\n")
    index()
    repo.touch_future("a.py", 3600)  # new mtime, identical bytes

    stats = index()
    assert stats.unchanged == 1 and stats.modified == 0


def test_same_second_edit_is_not_missed(repo, index, store):
    """The racily-clean case: an edit landing in the same second as the index,
    at an identical size, is invisible to stat and must still be caught."""
    repo.write("a.py", "def f():\n    return 111\n")
    index()
    repo.write("a.py", "def f():\n    return 222\n")  # same size, same second

    stats = index()
    assert stats.modified == 1
    assert fts_chunk_hits(store, "222") == 1


def test_edit_replaces_content_and_purges_the_old_text(repo, index, store):
    repo.write("a.py", "def old_marker_beta():\n    return 1\n")
    index()
    repo.write("a.py", "def new_marker_gamma():\n    return 1\n")
    repo.touch_future("a.py", 3600)
    stats = index()

    assert stats.modified == 1
    assert fts_symbol_hits(store, "old_marker_beta") == 0
    assert fts_symbol_hits(store, "new_marker_gamma") == 1
    assert fts_chunk_hits(store, "old_marker_beta") == 0
    assert orphans(store) == dict.fromkeys(orphans(store), 0)


def test_deleted_file_is_fully_purged_including_full_text(repo, index, store):
    repo.write("a.py", "def doomed_marker_delta():\n    return 1\n")
    repo.write("b.py", "def survivor():\n    return 2\n")
    index()
    (repo.root / "a.py").unlink()

    stats = index()
    assert stats.deleted == 1
    assert fts_symbol_hits(store, "doomed_marker_delta") == 0
    assert fts_chunk_hits(store, "doomed_marker_delta") == 0
    assert fts_symbol_hits(store, "survivor") == 1
    assert orphans(store) == dict.fromkeys(orphans(store), 0)


def test_rename_carries_content_to_the_new_path(repo, index, store):
    repo.write("a.py", "def moved_marker():\n    return 1\n")
    index()
    (repo.root / "a.py").rename(repo.root / "pkg_b.py")

    stats = index()
    assert (stats.added, stats.deleted) == (1, 1)
    row = store.conn.execute(
        "SELECT f.path FROM symbols s JOIN files f ON f.id = s.file_id "
        "WHERE s.name = 'moved_marker'"
    ).fetchone()
    assert row["path"] == "pkg_b.py"
    assert orphans(store) == dict.fromkeys(orphans(store), 0)


def test_generated_files_are_skipped(repo, index, store):
    repo.write("api/thing_pb2.py", "def generated_thing():\n    pass\n")
    repo.write("api/real.py", "def real_thing():\n    pass\n")
    index()
    assert fts_symbol_hits(store, "generated_thing") == 0
    assert fts_symbol_hits(store, "real_thing") == 1


def test_a_file_that_becomes_generated_is_removed(repo, index, store):
    repo.write("x.py", "def was_real():\n    pass\n")
    index()
    repo.write("x.py", "# Code generated by tool. DO NOT EDIT.\ndef was_real():\n    pass\n")
    repo.touch_future("x.py", 3600)
    index()
    assert fts_symbol_hits(store, "was_real") == 0
    assert orphans(store) == dict.fromkeys(orphans(store), 0)


def test_force_reparses_every_file(repo, index):
    repo.write("a.py", "def f():\n    return 1\n")
    index()
    repo.touch_future("a.py", -3600)
    stats = index(force=True)
    assert stats.modified == 1 and stats.unchanged == 0


def test_repeated_indexing_is_idempotent(repo, index, store):
    repo.write("a.py", "def f():\n    return 1\n")
    repo.write("pkg/b.ts", "export const g = () => 2;\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))
    first = store.counts(repo_id)
    for _ in range(3):
        index(force=True)
    assert store.counts(repo_id) == first
    assert orphans(store) == dict.fromkeys(orphans(store), 0)
