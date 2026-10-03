-- RepoLens index schema (v1).
-- One database file per repo, at <repo>/.repolens/index.db.
-- Tables beyond M1 (edges, modules, coverage) are created up front so the
-- analyzer can populate them without a migration.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT
);

CREATE TABLE IF NOT EXISTS repos (
  id INTEGER PRIMARY KEY,
  root TEXT UNIQUE NOT NULL,
  head_sha TEXT,
  indexed_at INTEGER,
  config_json TEXT
);

CREATE TABLE IF NOT EXISTS files (
  id INTEGER PRIMARY KEY,
  repo_id INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
  path TEXT NOT NULL,                 -- repo-relative, posix separators
  lang TEXT,
  sha256 TEXT NOT NULL,               -- content hash: the incrementality key
  size INTEGER NOT NULL,
  mtime INTEGER NOT NULL,             -- with size, the stat fast-path
  loc INTEGER NOT NULL DEFAULT 0,
  is_test INTEGER NOT NULL DEFAULT 0,
  is_generated INTEGER NOT NULL DEFAULT 0,
  parse_ok INTEGER NOT NULL DEFAULT 1,
  import_header TEXT,                 -- import block, re-attached at retrieval
  UNIQUE(repo_id, path)
);
CREATE INDEX IF NOT EXISTS idx_files_repo ON files(repo_id);
CREATE INDEX IF NOT EXISTS idx_files_lang ON files(repo_id, lang);

CREATE TABLE IF NOT EXISTS symbols (
  id INTEGER PRIMARY KEY,
  file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  parent_id INTEGER REFERENCES symbols(id) ON DELETE CASCADE,
  ord INTEGER NOT NULL,               -- position within the file
  kind TEXT NOT NULL,
  name TEXT NOT NULL,
  qualname TEXT NOT NULL,
  signature TEXT,
  docstring TEXT,
  search_tokens TEXT,                 -- name split on camelCase/snake_case
  start_line INTEGER NOT NULL,
  end_line INTEGER NOT NULL,
  body_start_line INTEGER,
  start_byte INTEGER NOT NULL,
  end_byte INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file_id);
CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_qual ON symbols(qualname);
-- Index the self-FK. Without it, deleting a file's symbols makes SQLite scan
-- the whole symbols table once per deleted row to enforce ON DELETE CASCADE.
CREATE INDEX IF NOT EXISTS idx_symbols_parent ON symbols(parent_id);

CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  symbol_id INTEGER REFERENCES symbols(id) ON DELETE SET NULL,
  ord INTEGER NOT NULL,
  label TEXT,
  start_line INTEGER NOT NULL,
  end_line INTEGER NOT NULL,
  text TEXT NOT NULL,                 -- the exact source span
  content_sha TEXT NOT NULL,          -- embedding cache key
  n_tokens INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_id);
CREATE INDEX IF NOT EXISTS idx_chunks_sha ON chunks(content_sha);
-- Likewise for chunks.symbol_id and its ON DELETE SET NULL.
CREATE INDEX IF NOT EXISTS idx_chunks_symbol ON chunks(symbol_id);

-- Content-addressed: a chunk whose text is unchanged is never re-embedded,
-- however much the file around it moved.
CREATE TABLE IF NOT EXISTS embeddings (
  content_sha TEXT NOT NULL,
  model TEXT NOT NULL,
  dim INTEGER NOT NULL,
  vec BLOB NOT NULL,                  -- float16 little-endian
  PRIMARY KEY (content_sha, model)
);

CREATE TABLE IF NOT EXISTS edges (
  id INTEGER PRIMARY KEY,
  repo_id INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
  src_file INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  dst_file INTEGER REFERENCES files(id) ON DELETE CASCADE,
  dst_external TEXT,                  -- set when the import leaves the repo
  kind TEXT NOT NULL,                 -- import | test_of | inherits | calls
  raw TEXT,
  module TEXT,                        -- as written, pre-resolution
  names TEXT,                         -- JSON list of imported names
  level INTEGER NOT NULL DEFAULT 0,   -- Python relative-import depth
  line INTEGER,
  confidence REAL NOT NULL DEFAULT 1.0
);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_file);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_file);
CREATE INDEX IF NOT EXISTS idx_edges_ext ON edges(repo_id, dst_external);

-- Derived per-file graph metrics. Recomputed wholesale by the analyzer, so
-- there is no incremental update path to keep consistent.
CREATE TABLE IF NOT EXISTS file_metrics (
  file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
  pagerank REAL,
  fan_in INTEGER,
  fan_out INTEGER,
  scc_id INTEGER                      -- shared by files in an import cycle
);
CREATE INDEX IF NOT EXISTS idx_file_metrics_rank ON file_metrics(pagerank DESC);

CREATE TABLE IF NOT EXISTS modules (
  id INTEGER PRIMARY KEY,
  repo_id INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
  name TEXT,
  path_prefix TEXT,
  summary TEXT,
  role TEXT,
  members_sha TEXT,                   -- cache key for the summary
  fan_in INTEGER, fan_out INTEGER, instability REAL
);

CREATE INDEX IF NOT EXISTS idx_modules_repo ON modules(repo_id);

CREATE TABLE IF NOT EXISTS module_members (
  module_id INTEGER NOT NULL REFERENCES modules(id) ON DELETE CASCADE,
  file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  centrality REAL,
  PRIMARY KEY (module_id, file_id)
);

-- module_members' primary key covers module_id; file_id needs its own.
CREATE INDEX IF NOT EXISTS idx_module_members_file ON module_members(file_id);

CREATE TABLE IF NOT EXISTS coverage (
  file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
  static_testers TEXT,
  line_rate REAL,
  covered_lines TEXT,
  source TEXT
);

CREATE TABLE IF NOT EXISTS query_log (
  id INTEGER PRIMARY KEY,
  repo_id INTEGER REFERENCES repos(id) ON DELETE CASCADE,
  question TEXT, plan_json TEXT, evidence_json TEXT, answer TEXT,
  tokens_in INTEGER, tokens_out INTEGER, latency_ms INTEGER,
  model TEXT, created_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_query_log_repo ON query_log(repo_id);

-- ---------------------------------------------------------------------------
-- Full-text indexes. Two of them, because prose and identifiers want different
-- tokenizers: 'porter unicode61' stems English in comments and docstrings,
-- while the symbol index keeps identifiers intact and relies on search_tokens
-- for the camelCase/snake_case expansions.
-- ---------------------------------------------------------------------------

CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks USING fts5(
  text,
  content='chunks', content_rowid='id',
  tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO fts_chunks(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO fts_chunks(fts_chunks, rowid, text) VALUES('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
  INSERT INTO fts_chunks(fts_chunks, rowid, text) VALUES('delete', old.id, old.text);
  INSERT INTO fts_chunks(rowid, text) VALUES (new.id, new.text);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS fts_symbols USING fts5(
  name, qualname, docstring, search_tokens,
  content='symbols', content_rowid='id',
  tokenize="unicode61 tokenchars '_$'"
);

CREATE TRIGGER IF NOT EXISTS symbols_ai AFTER INSERT ON symbols BEGIN
  INSERT INTO fts_symbols(rowid, name, qualname, docstring, search_tokens)
  VALUES (new.id, new.name, new.qualname, new.docstring, new.search_tokens);
END;
CREATE TRIGGER IF NOT EXISTS symbols_ad AFTER DELETE ON symbols BEGIN
  INSERT INTO fts_symbols(fts_symbols, rowid, name, qualname, docstring, search_tokens)
  VALUES('delete', old.id, old.name, old.qualname, old.docstring, old.search_tokens);
END;
CREATE TRIGGER IF NOT EXISTS symbols_au AFTER UPDATE ON symbols BEGIN
  INSERT INTO fts_symbols(fts_symbols, rowid, name, qualname, docstring, search_tokens)
  VALUES('delete', old.id, old.name, old.qualname, old.docstring, old.search_tokens);
  INSERT INTO fts_symbols(rowid, name, qualname, docstring, search_tokens)
  VALUES (new.id, new.name, new.qualname, new.docstring, new.search_tokens);
END;
