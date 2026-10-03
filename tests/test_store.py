"""Schema-level invariants.

These are cheap structural checks for failures that show up only at scale --
where a functional test on a ten-file fixture stays green and a real repo takes
four minutes.
"""

from __future__ import annotations

import pytest

from repolens.core.store.db import Store


def _tables(conn):
    return [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' AND name NOT LIKE 'fts_%'"
        )
    ]


def _indexed_columns(conn, table: str) -> set[str]:
    """Columns that are the leading column of some index, PK or UNIQUE."""
    cols = {
        r["name"]
        for r in conn.execute(f"PRAGMA table_info('{table}')")
        if r["pk"] == 1
    }
    for idx in conn.execute(f"PRAGMA index_list('{table}')"):
        info = list(conn.execute(f"PRAGMA index_info('{idx['name']}')"))
        if info:
            cols.add(min(info, key=lambda r: r["seqno"])["name"])
    return cols


def test_every_foreign_key_column_is_indexed(store: Store):
    """Regression: unindexed FKs made SQLite scan the whole child table once per
    deleted parent row. A --force re-index of Django took 247s instead of 7s."""
    conn = store.conn
    missing = []
    for table in _tables(conn):
        indexed = _indexed_columns(conn, table)
        for fk in conn.execute(f"PRAGMA foreign_key_list('{table}')"):
            col = fk["from"]
            if col not in indexed:
                missing.append(f"{table}.{col} -> {fk['table']}")
    assert not missing, "unindexed foreign keys: " + ", ".join(missing)


def test_foreign_keys_and_recursive_triggers_are_enabled(store: Store):
    # Both are load-bearing: FKs drive cascade cleanup, and without recursive
    # triggers a cascade delete would skip the FTS sync triggers.
    assert store.conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert store.conn.execute("PRAGMA recursive_triggers").fetchone()[0] == 1


def test_fts_tables_track_their_content_tables(store: Store, repo, index):
    repo.write("a.py", "def alpha():\n    return 1\n")
    repo.write("b.py", "def beta():\n    return 2\n")
    index()
    conn = store.conn
    for fts, base in (("fts_chunks", "chunks"), ("fts_symbols", "symbols")):
        n_fts = conn.execute(f"SELECT COUNT(*) FROM {fts}").fetchone()[0]
        n_base = conn.execute(f"SELECT COUNT(*) FROM {base}").fetchone()[0]
        assert n_fts == n_base, f"{fts} drifted from {base}"


@pytest.mark.parametrize("integrity", ["fts_chunks", "fts_symbols"])
def test_fts_integrity_survives_the_full_edit_cycle(store, repo, index, integrity):
    repo.write("a.py", "def alpha():\n    return 1\n")
    index()
    repo.write("a.py", "def alpha_renamed():\n    return 1\n")
    repo.touch_future("a.py", 3600)
    index()
    (repo.root / "a.py").unlink()
    index()
    store.conn.execute(
        f"INSERT INTO {integrity}({integrity}, rank) VALUES('integrity-check', 1)"
    )
