"""SQLite access layer.

One database file per repo. Everything the indexer writes for a single source
file lands in one transaction, so an interrupted index leaves a consistent (if
partial) database rather than half a file's chunks.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

from repolens.core.identifiers import search_tokens
from repolens.core.types import Chunk, ParsedFile

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

def schema_fingerprint() -> str:
    """Hash of schema.sql, so editing the schema can never go unnoticed.

    A hand-bumped version number is exactly what gets forgotten: `CREATE TABLE
    IF NOT EXISTS` leaves an old table in place, and the first symptom is an
    "no column named ..." error deep inside an unrelated command.
    """
    return hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest()[:16]


def _stored_fingerprint(db_path: Path) -> str | None:
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_fingerprint'").fetchone()
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return None
    return row[0] if row else None


def _discard_stale_index(db_path: Path) -> bool:
    """The index is derived data: if its schema is out of date, rebuild it."""
    if not db_path.exists() or _stored_fingerprint(db_path) == schema_fingerprint():
        return False
    for suffix in ("", "-wal", "-shm"):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)
    print(f"repolens: index schema changed; discarded {db_path} (re-run `index`)",
          file=sys.stderr)
    return True


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    _discard_stale_index(db_path)
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA foreign_keys = ON;
        -- Without this, FK cascade deletes skip the FTS sync triggers and the
        -- full-text index silently retains rows for deleted files.
        PRAGMA recursive_triggers = ON;
        PRAGMA temp_store = MEMORY;
        PRAGMA cache_size = -64000;
        PRAGMA mmap_size = 268435456;
        """
    )
    conn.executescript(SCHEMA_PATH.read_text())
    conn.execute(
        "INSERT INTO meta(key, value) VALUES('schema_fingerprint', ?) "
        "ON CONFLICT(key) DO NOTHING",
        (schema_fingerprint(),),
    )
    return conn


class Store:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    @classmethod
    def open(cls, root: Path) -> "Store":
        return cls(connect(Path(root) / ".repolens" / "index.db"))

    def close(self) -> None:
        """Idempotent: closing twice is a no-op rather than an error, so a
        failure on one teardown path cannot cascade into a second, misleading
        one."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self.conn.execute("PRAGMA optimize")
        self.conn.close()

    # -- repo -----------------------------------------------------------------

    def upsert_repo(self, root: str, head_sha: str | None = None) -> int:
        cur = self.conn.execute("SELECT id FROM repos WHERE root = ?", (root,))
        row = cur.fetchone()
        if row:
            return int(row["id"])
        cur = self.conn.execute(
            "INSERT INTO repos(root, head_sha, indexed_at) VALUES (?, ?, ?)",
            (root, head_sha, int(time.time())),
        )
        return int(cur.lastrowid)

    def last_indexed(self, repo_id: int) -> int:
        row = self.conn.execute(
            "SELECT indexed_at FROM repos WHERE id = ?", (repo_id,)
        ).fetchone()
        return int(row["indexed_at"] or 0) if row else 0

    def mark_indexed(self, repo_id: int, head_sha: str | None = None) -> None:
        self.conn.execute(
            "UPDATE repos SET indexed_at = ?, head_sha = COALESCE(?, head_sha) WHERE id = ?",
            (int(time.time()), head_sha, repo_id),
        )

    # -- incremental diff -----------------------------------------------------

    def file_state(self, repo_id: int) -> dict[str, tuple[int, str, int, int]]:
        """path -> (file_id, sha256, size, mtime) for the whole repo."""
        cur = self.conn.execute(
            "SELECT id, path, sha256, size, mtime FROM files WHERE repo_id = ?",
            (repo_id,),
        )
        return {
            r["path"]: (int(r["id"]), r["sha256"], int(r["size"]), int(r["mtime"]))
            for r in cur
        }

    def touch_stat(self, file_id: int, size: int, mtime: int) -> None:
        """Refresh the stat cache for a file whose content hashed unchanged."""
        self.conn.execute(
            "UPDATE files SET size = ?, mtime = ? WHERE id = ?", (size, mtime, file_id)
        )

    def delete_files(self, file_ids: list[int]) -> None:
        if not file_ids:
            return
        with _tx(self.conn):
            for fid in file_ids:
                self._purge_children(fid)
            self.conn.executemany(
                "DELETE FROM files WHERE id = ?", [(fid,) for fid in file_ids]
            )

    def _purge_children(self, file_id: int) -> None:
        # Order matters: chunks first, so deleting symbols does not trigger an
        # ON DELETE SET NULL update that needlessly reindexes chunk text.
        self.conn.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
        self.conn.execute("DELETE FROM symbols WHERE file_id = ?", (file_id,))
        self.conn.execute("DELETE FROM edges WHERE src_file = ?", (file_id,))
        self.conn.execute("DELETE FROM coverage WHERE file_id = ?", (file_id,))

    # -- writes ---------------------------------------------------------------

    def write_file(
        self,
        repo_id: int,
        *,
        file_id: int | None,
        path: str,
        sha256: str,
        size: int,
        mtime: int,
        loc: int,
        is_test: bool,
        is_generated: bool,
        parsed: ParsedFile,
        chunks: list[Chunk],
    ) -> int:
        """Replace everything the index knows about one source file."""
        with _tx(self.conn):
            if file_id is not None:
                self._purge_children(file_id)
                self.conn.execute(
                    "UPDATE files SET lang=?, sha256=?, size=?, mtime=?, loc=?, "
                    "is_test=?, is_generated=?, parse_ok=?, import_header=? WHERE id=?",
                    (
                        parsed.lang, sha256, size, mtime, loc, int(is_test),
                        int(is_generated), int(parsed.ok), parsed.import_header, file_id,
                    ),
                )
            else:
                cur = self.conn.execute(
                    "INSERT INTO files(repo_id, path, lang, sha256, size, mtime, loc, "
                    "is_test, is_generated, parse_ok, import_header) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        repo_id, path, parsed.lang, sha256, size, mtime, loc,
                        int(is_test), int(is_generated), int(parsed.ok),
                        parsed.import_header,
                    ),
                )
                file_id = int(cur.lastrowid)

            # Symbols are emitted parent-before-child by the parser's walk, so
            # a parent's row id is always known by the time a child needs it.
            symbol_ids: list[int] = []
            for i, sym in enumerate(parsed.symbols):
                parent_id = (
                    symbol_ids[sym.parent_index] if sym.parent_index is not None else None
                )
                cur = self.conn.execute(
                    "INSERT INTO symbols(file_id, parent_id, ord, kind, name, qualname, "
                    "signature, docstring, search_tokens, start_line, end_line, "
                    "body_start_line, start_byte, end_byte) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        file_id, parent_id, i, sym.kind, sym.name, sym.qualname,
                        sym.signature, sym.docstring,
                        search_tokens(sym.name, sym.qualname),
                        sym.start_line, sym.end_line, sym.body_start_line,
                        sym.start_byte, sym.end_byte,
                    ),
                )
                symbol_ids.append(int(cur.lastrowid))

            self.conn.executemany(
                "INSERT INTO chunks(file_id, symbol_id, ord, label, start_line, "
                "end_line, text, content_sha, n_tokens) VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (
                        file_id,
                        symbol_ids[c.symbol_index] if c.symbol_index is not None else None,
                        c.ord, c.label, c.start_line, c.end_line, c.text,
                        c.content_sha, c.n_tokens,
                    )
                    for c in chunks
                ],
            )

            # Imports land unresolved; the analyzer rewrites dst_file in M3.
            self.conn.executemany(
                "INSERT INTO edges(repo_id, src_file, dst_file, dst_external, kind, "
                "raw, module, names, level, line, confidence) "
                "VALUES (?,?,NULL,NULL,'import',?,?,?,?,?,0.0)",
                [
                    (repo_id, file_id, imp.raw, imp.module,
                     json.dumps(list(imp.names)), imp.level, imp.line)
                    for imp in parsed.imports
                ],
            )
        return file_id

    def transaction(self):
        """Group many write_file calls into one commit; nests safely."""
        return _tx(self.conn)

    # -- read-back (used by tests and the CLI) --------------------------------

    def all_files(self, repo_id: int):
        return self.conn.execute(
            "SELECT id, path, lang, is_test FROM files WHERE repo_id = ? ORDER BY path",
            (repo_id,),
        ).fetchall()

    def counts(self, repo_id: int) -> dict[str, int]:
        q = {
            "files": "SELECT COUNT(*) FROM files WHERE repo_id = ?",
            "symbols": "SELECT COUNT(*) FROM symbols s JOIN files f ON f.id = s.file_id WHERE f.repo_id = ?",
            "chunks": "SELECT COUNT(*) FROM chunks c JOIN files f ON f.id = c.file_id WHERE f.repo_id = ?",
            "edges": "SELECT COUNT(*) FROM edges WHERE repo_id = ?",
        }
        return {k: int(self.conn.execute(v, (repo_id,)).fetchone()[0]) for k, v in q.items()}

    def language_breakdown(self, repo_id: int) -> list[tuple[str, int, int]]:
        cur = self.conn.execute(
            "SELECT lang, COUNT(*) n, SUM(loc) loc FROM files WHERE repo_id = ? "
            "GROUP BY lang ORDER BY loc DESC",
            (repo_id,),
        )
        return [(r["lang"] or "other", int(r["n"]), int(r["loc"] or 0)) for r in cur]


class _tx:
    """Explicit transaction; isolation_level=None means we drive BEGIN/COMMIT."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.owns = False

    def __enter__(self):
        if not self.conn.in_transaction:
            self.conn.execute("BEGIN")
            self.owns = True
        return self.conn

    def __exit__(self, exc_type, exc, tb):
        if not self.owns:
            return False
        if exc_type:
            self.conn.execute("ROLLBACK")
        else:
            self.conn.execute("COMMIT")
        return False
