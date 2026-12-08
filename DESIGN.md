# RepoLens — Design

Local-first repository archaeology assistant. Point it at an unfamiliar codebase; it
builds a structural map (modules, dependencies, test coverage) and answers
architectural questions with file-and-line evidence.

**Stack:** Python 3.11+, FastAPI, SQLite (FTS5 + vectors), tree-sitter, Claude API.

---

## 1. Goals and non-goals

**Goals**
- Answer "where does X live", "what depends on Y", "what is module Z for", "what's
  untested and load-bearing" on a repo the user has never read.
- Every claim carries `path:line-line` evidence that actually exists in the retrieved
  context. No unsourced assertions.
- Incremental: re-indexing after a `git pull` costs proportional to the diff, not the repo.
- Local-first: the index, the graph, and the DB never leave the machine. Only the
  retrieved context slice goes to the model, and a fully-local embedding path is supported.
- Accuracy is measurable and regression-gated across model and prompt changes.

**Non-goals**
- Not an editor/agent — RepoLens reads and explains, it doesn't write code.
- Not a full type-resolving compiler frontend. Import-level resolution + heuristics,
  with graceful degradation on dynamic imports.
- Not multi-tenant or hosted. Single user, single machine.

---

## 2. Architecture

```
                         ┌──────────────────────────────────────┐
  repo on disk ────────► │  INDEXER                             │
                         │  walk → hash → parse → chunk → embed │
                         └───────────────┬──────────────────────┘
                                         │
                    ┌────────────────────┴────────────────────┐
                    │            SQLite (one file)            │
                    │  files · symbols · chunks · vectors      │
                    │  edges · modules · coverage · runs       │
                    │  FTS5 (text + identifiers)               │
                    └────────────────────┬────────────────────┘
                                         │
        ┌────────────────┬───────────────┼───────────────┬─────────────────┐
        │                │               │               │                 │
   ┌────▼─────┐   ┌──────▼──────┐  ┌─────▼──────┐  ┌─────▼──────┐  ┌───────▼──────┐
   │ ANALYZER │   │  RETRIEVER  │  │  BUDGETER  │  │ SYNTHESIZER│  │ EVAL HARNESS │
   │ modules  │   │ BM25 + vec  │  │ tiered     │  │ Claude +   │  │ golden set,  │
   │ graph    │   │ + graph hop │  │ knapsack   │  │ citation   │  │ metrics,     │
   │ coverage │   │ → RRF fuse  │  │ packing    │  │ validator  │  │ run diffing  │
   └──────────┘   └─────────────┘  └────────────┘  └────────────┘  └──────────────┘
                                         │
                              FastAPI  ·  CLI  ·  SSE stream
```

Everything is a library first; FastAPI and the CLI are thin shells over
`repolens.core`. That keeps the eval harness able to call the pipeline in-process
without HTTP.

---

## 3. Data model

One SQLite file per repo at `.repolens/index.db`. WAL mode, `synchronous=NORMAL`.

```sql
CREATE TABLE repos (
  id INTEGER PRIMARY KEY,
  root TEXT UNIQUE NOT NULL,
  head_sha TEXT,                  -- git HEAD at last index, NULL if not a repo
  indexed_at INTEGER,
  config_json TEXT
);

CREATE TABLE files (
  id INTEGER PRIMARY KEY,
  repo_id INTEGER NOT NULL REFERENCES repos(id),
  path TEXT NOT NULL,             -- repo-relative, posix separators
  lang TEXT,                      -- python | typescript | go | ...
  sha256 TEXT NOT NULL,           -- content hash: the incrementality key
  size INTEGER,
  loc INTEGER,
  is_test INTEGER DEFAULT 0,
  is_generated INTEGER DEFAULT 0, -- vendored/, *.pb.go, minified, lockfiles
  parse_ok INTEGER DEFAULT 1,
  import_header TEXT,             -- stored once, re-attached at retrieval
  mtime INTEGER,
  UNIQUE(repo_id, path)
);

CREATE TABLE symbols (
  id INTEGER PRIMARY KEY,
  file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  parent_id INTEGER REFERENCES symbols(id),   -- method → class
  kind TEXT,                      -- function | class | method | const | type
  name TEXT NOT NULL,
  qualname TEXT,                  -- pkg.mod.Class.method
  signature TEXT,
  docstring TEXT,
  search_tokens TEXT,             -- camelCase/snake_case expansion, for FTS
  start_line INTEGER, end_line INTEGER, body_start_line INTEGER,
  start_byte INTEGER, end_byte INTEGER
);
CREATE INDEX idx_symbols_name ON symbols(name);
CREATE INDEX idx_symbols_parent ON symbols(parent_id);   -- see §13

CREATE TABLE chunks (
  id INTEGER PRIMARY KEY,
  file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  symbol_id INTEGER REFERENCES symbols(id),
  ord INTEGER,                    -- position within file
  label TEXT,                     -- 'parse_config', 'Store (part 2/3)'
  start_line INTEGER, end_line INTEGER,
  text TEXT NOT NULL,             -- the exact source span, byte for byte
  content_sha TEXT NOT NULL,      -- embedding cache key
  n_tokens INTEGER
);
CREATE INDEX idx_chunks_sha ON chunks(content_sha);
CREATE INDEX idx_chunks_symbol ON chunks(symbol_id);     -- see §13

-- content-addressed: a chunk that moves files is never re-embedded
CREATE TABLE embeddings (
  content_sha TEXT PRIMARY KEY,
  model TEXT NOT NULL,
  dim INTEGER NOT NULL,
  vec BLOB NOT NULL               -- float16 little-endian
);

CREATE TABLE edges (
  id INTEGER PRIMARY KEY,
  repo_id INTEGER NOT NULL,
  src_file INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  dst_file INTEGER REFERENCES files(id),      -- NULL ⇒ external
  dst_external TEXT,                          -- 'requests', 'react'
  kind TEXT,                      -- import | test_of | inherits | calls
  raw TEXT,                       -- the literal import statement
  line INTEGER,
  confidence REAL DEFAULT 1.0     -- <1.0 for heuristic resolution
);
CREATE INDEX idx_edges_src ON edges(src_file);
CREATE INDEX idx_edges_dst ON edges(dst_file);

CREATE TABLE modules (
  id INTEGER PRIMARY KEY,
  repo_id INTEGER NOT NULL,
  name TEXT,                      -- LLM-named, e.g. "Auth & Session"
  path_prefix TEXT,               -- dominant directory
  summary TEXT,                   -- one paragraph, LLM-written
  role TEXT,                      -- entrypoint | core | adapter | util | test
  members_sha TEXT,               -- hash of member file shas → cache key
  fan_in INTEGER, fan_out INTEGER, instability REAL
);
CREATE TABLE module_members (
  module_id INTEGER REFERENCES modules(id) ON DELETE CASCADE,
  file_id INTEGER REFERENCES files(id) ON DELETE CASCADE,
  centrality REAL,                -- PageRank within the cluster
  PRIMARY KEY (module_id, file_id)
);

CREATE TABLE coverage (
  file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
  static_testers TEXT,            -- JSON [file_id, ...] from test→src edges
  line_rate REAL,                 -- from coverage.xml / lcov, NULL if absent
  covered_lines TEXT,             -- JSON run-length ranges
  source TEXT                     -- static | cobertura | lcov | coveragepy
);

-- FTS: two indexes, because prose and identifiers want different tokenizers
CREATE VIRTUAL TABLE fts_chunks USING fts5(
  text, content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE VIRTUAL TABLE fts_symbols USING fts5(
  name, qualname, docstring, content='symbols', content_rowid='id',
  tokenize="unicode61 tokenchars '_'"     -- + camelCase split at write time
);

CREATE TABLE query_log (               -- feeds eval + answer cache
  id INTEGER PRIMARY KEY, repo_id INTEGER, question TEXT,
  plan_json TEXT, evidence_json TEXT, answer TEXT,
  tokens_in INTEGER, tokens_out INTEGER, latency_ms INTEGER,
  model TEXT, created_at INTEGER
);
```

**Why SQLite for vectors too.** For repos under ~200k chunks (a 500k-LOC codebase),
brute-force cosine over a memory-mapped `float16` matrix is 10–30 ms — faster than the
round trip to any vector service and with zero extra dependencies. The vector store is
behind a `VectorIndex` protocol so `sqlite-vec` or FAISS can drop in when a repo
outgrows it. Start brute-force; the abstraction is one file.

---

## 4. Indexing pipeline

### 4.1 Incremental walk

```
walk(root, respecting .gitignore + .repolensignore)
  → filter: known extension, size < 1 MB, not generated, not binary
  → for each: sha256(content)
  → diff against files table by (path, sha256)
      new       → parse, chunk, embed
      changed   → delete old symbols/chunks (cascade), re-parse
      unchanged → skip entirely (no read past the hash)
      missing   → delete row, cascade
```

Cost of a typical `git pull`: hash every file (fast, ~1 GB/s), re-parse the handful that
changed. On a git repo, `git diff --name-status <last_head>..HEAD` short-circuits even
the hashing pass; the hash walk stays as the fallback for dirty trees and non-git dirs.

Three things invalidate more than the file itself, and each has an explicit trigger:

| Change | Invalidates |
|---|---|
| file content | its symbols, chunks, outbound edges, coverage row |
| edge set changes | module clustering for the affected components |
| module membership | that module's `summary` (via `members_sha`) |
| embedding model | all rows in `embeddings` (keyed by `model`) |

Embeddings are content-addressed, so a file that is renamed or a function that moves
between files re-embeds nothing.

### 4.2 Parsing and chunking

tree-sitter grammars for Python, TypeScript/JS, Go, Java, Rust, Ruby, C/C++. Per file we
extract the symbol tree (with byte spans and docstrings) and the import list.

Chunking is symbol-aware, which matters more than any retrieval tuning:

- One chunk per top-level symbol, with the file's import block prepended as a header
  comment so a retrieved function carries its own context.
- Symbols over the chunk ceiling (~1200 tokens) split at statement boundaries with
  3-line overlap, each part labelled `def foo (part 2/3)`.
- Small adjacent symbols coalesce up to the ceiling — a file of 20 one-line helpers
  becomes one chunk, not twenty.
- Unparseable files (unsupported language, syntax errors) fall back to 60-line windows
  with 10-line overlap. Markdown/config chunk on headings and top-level keys.

Every chunk keeps `(file_id, start_line, end_line)`. That tuple is what eventually
becomes a citation, so it is exact by construction rather than recovered by matching
text after the fact.

### 4.3 Embeddings

Default: Voyage `voyage-code-3` (code-tuned) via API. Local fallback:
`bge-small-en-v1.5` through `sentence-transformers` for fully-offline operation —
selected by config, recorded in `embeddings.model`, and changing it forces a rebuild.

Embedded text is not the raw chunk: it is `{path}\n{qualname}\n{signature}\n{docstring}\n{body}`.
The path and qualname carry a surprising amount of the semantic signal ("this is in
`billing/webhooks/stripe.py`") and cost almost nothing.

Batched 128 at a time, concurrent with parsing, with a resumable job so a killed index
run restarts from the last committed batch.

---

## 5. Analysis

### 5.1 Dependency graph

Import resolution per language, best-effort with recorded confidence:

- **Python** — build a module→file table from the package layout (`__init__.py`,
  `pyproject.toml` `packages`/`src` layout). Resolve absolute and relative imports
  exactly (confidence 1.0). `importlib`/`__import__` string arguments resolved when
  literal (0.6), dropped otherwise.
- **TS/JS** — `tsconfig.json` `paths` + `baseUrl`, then Node resolution
  (`index.*`, extension ladder, `package.json` `exports`). Monorepo workspace globs
  map internal package names to directories.
- **Go/Rust/Java** — module path from `go.mod` / `Cargo.toml` / package declarations.

Unresolved imports become `dst_external` rows, which is itself a useful output: the
third-party surface area of the repo, ranked by usage.

Derived, computed once per index and cached:
- **SCCs** (Tarjan) over the file graph → cyclic clusters, surfaced as a health finding.
- **PageRank** over the graph as stored → "what is most depended upon", the ranking
  used to pick the files worth reading first. (Not reversed, as an earlier draft of
  this document said: an import edge already points from the importer to the thing
  it depends on, which is the direction of endorsement PageRank expects.)
- **Fan-in/fan-out and instability** `I = Ce / (Ca + Ce)` per module.

### 5.2 Module inference

Directories are a decent prior and a bad answer — real modules cut across them. Three
layers, cheap to expensive:

1. **Prior:** directory tree, collapsing single-child chains.
2. **Cluster:** Leiden community detection on the undirected file graph, edge weight =
   import count, resolution tuned so cluster count lands near `sqrt(n_files)`. Test
   files are excluded from clustering and attached afterward to whatever they test.
3. **Reconcile:** a cluster that is ≥80% inside one directory takes that directory's
   identity. A cluster spanning directories is kept as a cross-cutting module and
   flagged as such — those are exactly the ones a newcomer can't see from the tree.

Naming and summarization is the only LLM call in indexing: for each module, feed the top
8 files by within-cluster PageRank as signature skeletons (declarations + docstrings,
bodies elided) and ask for a name, a one-paragraph purpose, and a role classification.
Keyed by `members_sha`, so re-indexing a repo where one module changed re-summarizes
one module. A 40-module repo costs ~40 short calls once, then near zero.

### 5.3 Test coverage

Two independent signals, merged:

- **Static (always available).** Test files identified by convention (`test_*.py`,
  `*_test.go`, `*.spec.ts`, `tests/` roots, framework imports). Their resolved imports
  become `test_of` edges. Refined to symbol level: a test importing `parse_config` and
  referencing that identifier links to that symbol, not just the file.
- **Dynamic (if present).** Parse `coverage.xml` (Cobertura), `lcov.info`, or
  `.coverage`, if one is lying around or the user runs `repolens coverage --run`.
  Gives real line rates.

The output that matters is not a coverage percentage. It is the join:

```sql
-- load-bearing and untested: high centrality, no inbound test edges
SELECT f.path, m.name, pr.rank
FROM files f JOIN pagerank pr ON pr.file_id = f.id
LEFT JOIN coverage c ON c.file_id = f.id
WHERE f.is_test = 0 AND (c.static_testers IS NULL OR c.static_testers = '[]')
ORDER BY pr.rank DESC LIMIT 20;
```


**As built (M5), and where it departs from the above.**

- `test_of` edges were not added to the edge table; the static signal is
  `coverage.static_testers` (a JSON list of test paths per source file),
  recomputed on every `--analyze`. Symbol-level refinement is not built.
- Static reach follows four links: a direct import, a name imported through an
  `__init__` re-export, `pkg.Name` attributes after a bare `import pkg`, and
  inheritance (a test using a subclass exercises the base it inherits from, with
  `X as Y` aliases resolved). Each was added because the Flask comparison below
  showed the previous version wrong, not speculatively.
- **Derived import edges keep one row per (file, target, module)**, so several
  `from .m import ...` statements collapse to the first one's names. Coverage
  rebuilds names and aliases from the per-statement `import` rows instead of
  changing the derived table, which would have shifted graph weights.
- **No indirect tier.** "Reachable by importing something a test imports" was
  tried and dropped: with a re-exporting `__init__`, everything is reachable, so
  the tier carries no information.
- **The ranking is two lists, not one.** A single `centrality x (1 - coverage)`
  list put a 92%-covered hub above files that nothing tests. *Untested* is a
  category (ranked by centrality); *partially covered* is a degree (centrality x
  uncovered share).
- Dynamic input is Cobertura XML and lcov. `.coverage` is not parsed directly: it
  stores executed lines but not the executable ones, so a rate needs the
  coverage.py library. `repolens coverage --run` shells out to it, with
  `--source=.` so never-imported files read 0% instead of being absent.
- **Static "untested" is an upper bound on untested-ness.** Registration and
  dispatch (blueprints, routes, plugins, DI) run code with no import edge:
  Flask's tutorial `auth.py` is exercised by its tests through HTTP and listed
  as untested by static analysis. Only a measured report removes this; the route
  text states it so a model does not present "no test imports it" as "never runs".
- Validation: Flask 3.0.3's test suite under coverage.py (475 pass) versus the
  static signal. A static "untested" file averaging 94% measured coverage was the
  bug that found the inheritance gap.

---

## 6. Retrieval

### 6.1 Planning

A question is classified — regex fast-path first, one cheap Haiku call otherwise — into
an intent that selects a retrieval plan:

| Intent | Plan |
|---|---|
| `locate` ("where is X handled") | symbol FTS heavy, 1-hop expansion |
| `explain_module` | module summaries + top-centrality members, skeletons over bodies |
| `trace_dependency` | graph traversal is primary; retrieval only seeds the start node |
| `coverage` | structured SQL, retrieval only for the narrative |
| `architecture` | repo card + all module summaries + top-PageRank files |
| `general` | full hybrid, no shortcuts |

`trace_dependency` and `coverage` are worth calling out: the honest answer comes from a
graph walk or a SQL query, not from embedding similarity. Routing them away from the
vector store is what keeps "what calls this?" from being approximately right.

### 6.2 Hybrid search

Three retrievers run concurrently over the plan's scope:

1. **Lexical chunks** — FTS5 BM25 over chunk text.
2. **Lexical symbols** — FTS5 over names/qualnames/docstrings, with camelCase and
   snake_case split at write time so `parseConfig` matches `parse config`. Exact
   identifier matches get a large boost; this is the retriever that carries "where is
   `UserSession` defined" and where embeddings reliably underperform.
3. **Semantic** — cosine over chunk vectors.

Fused with **Reciprocal Rank Fusion**, `score = Σ 1/(60 + rank_i)` — no score
normalization between incomparable scales, and it degrades gracefully when one retriever
returns garbage.

**Graph expansion.** Take the top 10 fused files, pull 1-hop import neighbors and their
module summaries, admit them at 0.4 weight. This is the step that makes architectural
answers correct: the explanation of a behavior usually lives in the caller or the
config, one edge away from the lexical match.

**Rerank.** Batch the top 50 candidates as one-line headers (`path:lines · qualname ·
first line of docstring`) into a single Claude call that returns relevance grades. One
round trip, ~2k tokens, and it reorders far better than either raw score.

---

## 7. Context budgeting

The budget is a real constraint with a real allocator, not a truncation.

```
B = model_window − reserved_output − prompt_overhead      # e.g. 120k
```

Packed in tiers, each with a floor and a ceiling:

| Tier | Content | Share |
|---|---|---|
| 0 | Repo card: name, languages, LOC, tree to depth 2, module list with one-liners | fixed ~2k |
| 1 | Full summaries of modules touched by the query | ≤ 8% |
| 2 | Signature skeletons for candidate files — declarations + docstrings, bodies `...` | ≤ 25% |
| 3 | Full chunk bodies, best-first | remainder |

Tier 2 is where the leverage is. A 400-line file elides to a 40-line skeleton that
tree-sitter produces exactly, and for most questions the skeleton is the answer —
letting ten files fit where two bodies would have.

Packing rules:
- Greedy by `score / n_tokens` (fractional knapsack), which beats packing by raw score.
- **Breadth floor:** at least one chunk from each of the top 5 distinct files before any
  file gets a second. Prevents one verbose file from eating the window and producing an
  answer that cites a single location.
- **Span merging:** adjacent or overlapping chunks from one file merge into a single
  quoted span with a unified line range. Cheaper and easier for the model to reason over.
- **Demotion, not truncation:** an item that doesn't fit as a body is retried as a
  skeleton, then as a one-line header, before being dropped.
- Everything packed is recorded in an `EvidenceSet` — the exact `(path, start, end,
  chunk_id)` list handed to the synthesizer.

### 7.1 Synthesis and citation validation

The prompt gets the packed context with every span labelled `[path:start-end]` and
requires each factual claim to carry one of those tags. Then the loop closes:

```python
cited = parse_citations(answer)                       # [path:start-end]
for c in cited:
    if c not in evidence_set:            # hallucinated location
        answer = flag_unsupported(answer, c)
    elif not overlaps(c, evidence_set[c.path]):       # real file, wrong lines
        answer = repair_span(answer, c)  # snap to the containing packed span
```

Citations that name a file never retrieved, or lines outside what was actually shown,
are stripped and the sentence is marked unsupported rather than silently shipped. A
response is returned with `evidence: [{path, lines, snippet}]` alongside the prose, so
the UI can render click-through and the eval harness can score citations mechanically.
Sub-30% supported-claim ratio triggers a single re-ask with an expanded budget.

---

## 8. Regression suite

The point of the eval harness is answering "did upgrading the model, or rewriting the
packer, make this better or worse" with a number instead of a vibe.

**Fixtures.** Small real repos vendored at pinned commits (`flask`, `httpx`, a TS
monorepo, a Go service), plus one intentionally gnarly synthetic repo with circular
imports, dynamic dispatch, and a cross-cutting module. Pinning commits is what makes
expected answers stable.

**Cases** — `evals/cases/*.yaml`:

```yaml
- id: httpx-retry-location
  fixture: httpx@0.27.0
  question: "Where is connection retry logic implemented, and what configures it?"
  intent: locate
  must_cite: ["httpx/_transports/default.py", "httpx/_config.py"]
  must_not_cite: ["tests/**"]
  must_mention: ["max_retries", "HTTPTransport"]
  rubric: "Identifies that retries live in the transport layer, not the client."
```

**Metrics**, split by whether they need a judge:

*Deterministic (gate CI, zero variance):*
- Retrieval recall@k and MRR against `must_cite`
- Context precision — fraction of packed tokens from files in the gold set
- Citation precision — fraction of citations that resolve to real, retrieved spans
- Citation recall — fraction of `must_cite` files actually cited
- Tokens in/out, latency p50/p95, cost per query

*Judged (tracked, flagged, don't hard-gate):*
- Faithfulness: is each claim supported by the packed context
- Correctness: answer vs. rubric
- Run at temperature 0, best-of-3 majority, judge model pinned separately from the
  answering model so upgrading one doesn't silently move the other's scores

**Runner.** `repolens eval run --tag before` writes `evals/runs/<ts>.json` with per-case
detail. `repolens eval compare before after` prints a per-metric delta table and lists
every case that flipped, so a "+3% average" that hides two regressions is visible.
Retrieval metrics run without any LLM call — the fast inner loop for tuning fusion
weights and packer heuristics is seconds and free.

---

## 9. Interfaces

```
POST /repos                {path}                  → repo_id
POST /repos/{id}/index     {force?}                → job_id;  GET .../jobs/{job_id} SSE
GET  /repos/{id}/overview                          → repo card, modules, health findings
GET  /repos/{id}/modules/{mid}                     → summary, members, deps, coverage
GET  /repos/{id}/graph     ?scope=module|file&focus=  → nodes/edges for viz
GET  /repos/{id}/coverage  ?sort=risk              → untested-and-central ranking
GET  /repos/{id}/search    ?q=&mode=hybrid|lexical|semantic  → ranked chunks
POST /repos/{id}/ask       {question, budget?}     → SSE: plan → evidence → answer tokens
```

`ask` streams the evidence set *before* the prose. The user sees which files are being
read while the answer is still generating, which is both better UX and a fast way to
notice bad retrieval without waiting for the answer.

CLI mirrors it: `repolens index .`, `repolens ask "..."`, `repolens map`,
`repolens coverage --risk`, `repolens eval run|compare`.

---

## 10. Layout

```
repolens/
  core/
    indexer/      walker.py  hasher.py  parser.py  chunker.py  embedder.py
    analyze/      imports.py  graph.py  modules.py  coverage.py
    retrieve/     planner.py  lexical.py  semantic.py  fusion.py  rerank.py  expand.py
    context/      budget.py  skeleton.py  pack.py  evidence.py
    synth/        prompts.py  answer.py  citations.py
    store/        schema.sql  db.py  vectors.py  migrations/
  api/            app.py  routes/  sse.py
  cli/            main.py
  langs/          python.py  typescript.py  go.py  ...   # one Language protocol impl each
evals/
  fixtures/  cases/  runner.py  metrics.py  judges.py  runs/
tests/
```

`langs/` implements one protocol — `parse_symbols`, `parse_imports`, `resolve_import`,
`is_test_file`, `skeleton` — so adding a language is one file and a grammar, touching
nothing else.

---

## 11. Build order

| Milestone | Delivers | Proof it works |
|---|---|---|
| M1 ✅ | Walk, hash, tree-sitter parse, chunk, SQLite schema, FTS5 | **done** — Django (682k LOC) cold in 4.9 s, re-index in 0.17 s |
| M2 ✅ | Embeddings, hybrid retrieval, RRF, `search` | **done** — Flask suite: hybrid recall@10 1.00, MRR 0.95 |
| M3 ✅ | Import resolution, graph, module clustering + summaries | **done** — 100% import resolution on Flask/Django, 99% on vite |
| M4 ◐ | Budgeter, skeletons, synthesis, citation validation, `ask` | **partly** — enforcement built and adversarially tested; a real model has run (Gemini, smoke test); planner and rerank built; the ≥0.95 target still needs an answer-quality eval |
| M5 ✅ | Coverage (static + dynamic), risk ranking | **built** — static links (re-exports, aliases, inheritance) + Cobertura/lcov; checked against Flask's real test run (22/22 `src/` files agree). Symbol-level refinement not built |
| M6 ◐ | Eval harness, 40+ cases, `compare`, CI gate | **built, with caveats** — 68 cases across three suites (24 retrieval, 30 route, 14 answer), exact-set cases generated from `ast`, signed delta tables with a sign test, a gate that replays recorded replies (exit 0 / 1 regression / 2 stale). The workflow has not run on GitHub; one model has a full recording; capable models saturate the answer suite |
| M7 ✅ | FastAPI + SSE, graph viz endpoint | **done** — cold Flask clone to queryable in 1 s through the API (227 streamed progress events); `ask` streams evidence before prose; path confinement enforced |

M1–M2 are the load-bearing ones: symbol-aware chunking and honest hybrid retrieval
determine the ceiling on everything above them. The temptation is to reach for the LLM
early; almost every accuracy win here is in the index.

---

## 12. Implementation notes

Where the build departed from the design above, and why.

**Chunk text is the raw source span; the import header lives on the file.**
The design had each chunk carry the file's import block inline. Doing that
breaks the correspondence between `chunk.text` and `[start_line, end_line]` --
the thing citation accuracy rests on -- and duplicates the header across every
chunk in the file. The header is stored once in `files.import_header` and
re-attached at retrieval instead.

**`symbols.search_tokens` is a real column.** FTS5 external-content tables can
only index columns that exist on the base table, so the camelCase/snake_case
expansion is materialised at write time rather than computed inside the index.

**`content_sha` covers path + qualname + body.** Those first two carry real
semantic signal and are part of what gets embedded, so a rename does re-embed.
The property that actually pays off is narrower than first claimed but still
the important one: *editing one function re-embeds that function and nothing
else in the file.*

**Coalescing stops at 400 tokens, not the 1200-token ceiling.** Merging small
neighbours all the way to the ceiling swallowed whole files into single
omnibus chunks, discarding the symbol-level citation that parsing exists to
provide. Small helpers still merge; substantial definitions stay addressable.

**The stat fast-path re-hashes recent files.** A file written in the same
second as the previous index, at an identical size, is invisible to `stat`.
Git calls this "racily clean" and re-hashes; so does RepoLens.

**JS/TS test blocks are lifted into symbols.** `describe(...)`/`it(...)` are
anonymous arrow functions to the grammar, so a 2,400-line spec file indexed as
zero symbols. Their title strings are the most citable thing in a test suite --
and they give M5's coverage edges something to attach to.

**An eval must not grade the tool against itself (M6).** Cases generated from
the index would pass by construction, so the graph cases take their ground truth
from `ast` and a separate, deliberately narrow import resolver. The first run
disagreed on 8 of 18 cases: some were bugs in that resolver, and one was a real
defect in the parser (imports below depth 3 were never recorded). A disagreement
with an independent oracle is information; agreement with your own index is not.

**A cache key must cover every input of the value it guards (M6).** The
embedding cache already follows this. The module-summary cache did not: it
hashed file contents, but a summary also names the most central members and
quotes fan-in/out, so a change to the graph alone reused a stale summary and a
fresh checkout differed from an updated one. The CI rehearsal -- cloning fresh
and replaying recorded replies -- found it as a stale-cache result, which is why
the gate separates "stale" (exit 2) from "regression" (exit 1).

**Replay-based gating trades coverage of change for reproducibility.** Any change
to packing, ranking, planning or prompts changes the prompt hash, so recorded
replies stop applying and the gate reports stale until the suite is re-recorded
and the baseline deliberately updated. That is the intent -- a stale reply must
never be scored as if it belonged to new behaviour -- but it makes a re-record
(model calls, quota) the price of any retrieval change, and the free Gemini tier
caps that at ~20 calls per model per day.

**The API stores nothing about a repository.** The index lives with the repo
at `<repo>/.repolens/index.db`, so the server keeps only an id-to-path map. Ids
are derived from the absolute path rather than assigned, which makes
`POST /repos` idempotent across restarts.

**Path confinement is the only real access control, and it is re-checked.** The
API takes a filesystem path and will index and then serve whatever it is given,
so `serve --root` restricts every acceptable path to one subtree, and the check
runs on *every* lookup rather than only at registration -- otherwise an entry
written before a root was set would outlive its confinement. The server binds
to loopback and is unauthenticated; that is the trade a local-first tool makes,
and it is stated rather than hidden.

**Persisted facts are instant; derived facts are explicit.** `/overview`,
`/modules` and `/coverage` read tables the analyzer already wrote, including
cycles (recovered from the stored `scc_id` rather than re-running Tarjan), so
they answer in milliseconds. `/clusters` is the one read endpoint that rebuilds
the graph, which is why it is a separate endpoint instead of making every
overview pay for a Leiden run.

**Jobs are in memory, and that is a decision.** A job's *result* is durable --
it is the index on disk -- so a lost job record costs only the progress log,
and the work is re-runnable and incremental. A job stream replays its backlog
on connect, because a client that subscribes a moment after POSTing would
otherwise miss a fast job entirely.

**`ask` streams evidence before prose, but not tokens.** The evidence-first
ordering is real and tested (`accepted → evidence → answer → done`). The prose
arrives as one event because the model interface is a blocking `complete()`;
token streaming needs a streaming method on the provider, which is not built.

**Model failures propagate out of `ask()` and are handled in the shells.** An
early attempt caught them inside `ask()` so the CLI could keep showing
evidence. That broke the eval harness, which distinguishes `QuotaExhausted`
from a one-off failure and needs both -- and its tests caught it. `ask()` now
propagates, and the CLI and API each decide how to present an outage, using the
`on_evidence` hook to keep the retrieval visible. A provider returning 503 ends
with "the question went unanswered, not unresearched" and the files it read,
not a urllib traceback.

**Citation coverage is containment, not overlap.** The first implementation
accepted a citation if its range overlapped anything shown. That let a model
cite `app.py:138-260` when only `100-140` had been packed -- it starts in the
right place, so it looks right, while claiming 120 lines nobody saw. Coverage
now requires the cited range to lie wholly inside a shown span; a range that
merely overlaps is *repaired* by snapping to the span, and one that overlaps
nothing is stripped.

**The ≥0.95 citation-precision target is not yet demonstrated.** Without an API
key the pipeline runs against a deterministic stand-in that can only cite
headings it was handed, so it scores 1.00 tautologically. What *is* demonstrated
is the enforcement: adversarial stubs that emit hallucinated files and drifted
ranges are caught, stripped and counted. The number becomes meaningful the first
time a real model answers; the mechanism is already real.

**The stand-in model is a testing device, not a placeholder.** `EchoModel`
makes packing, rendering, citation parsing, validation and repair runnable with
no key and no network, so everything except the prose is exercised in CI.

**Graph expansion is built, measured, and off by default.** One-hop import
neighbours join fusion as a fourth channel at weight 0.4. On the Flask suite it
changes nothing -- the channel is live (50 candidates per query) but never
promotes a new file into the top 10, because the suite is saturated at
recall@10 = 1.00. Rather than ship an unmeasured default, it is behind
`--expand`. Its value should show in answer quality on harder questions, which
cannot be measured here yet.

**Test files get bodies but not skeletons.** A test file's skeleton is a list
of `test_*` names -- near-zero information for "how does X work" -- and it was
consuming 9% of every context window. Skipping those skeletons when the question
is not about tests moved context precision from 0.19 to 0.21 with citation
recall unchanged at 1.00, and cut ~4,700 tokens per question. Bodies stay
eligible, because a test can genuinely demonstrate usage.

**Planner and rerank (built late in M4).** The planner is regex-first with an
opt-in model classifier; `trace_dependency`, `architecture` and `explain_module`
route away from similarity search, `coverage` is flagged as waiting on M5.
`locate` does not expand a hop, as §6.1 suggests: on the Flask suite expansion
changed nothing (the suite is saturated), so it stays opt-in. The rerank is
model-based, reorder-only and fails open. It was measured on only 3 of 10 cases
because the free Gemini tier capped requests (20/day); one improved, two were
already at ceiling. Both are open to a real evaluation, not settled decisions.

**Graph communities are findings, not modules.** This is the largest departure
from the design above, and it was forced by measurement. §5.2 assumed Leiden
communities would mostly sit inside one directory, with the tree merely naming
them. On Django they do not: communities are **0% directory-cohesive** at
coarse resolution and never exceed **38%** at fine resolution. Its dependency
communities genuinely cut across its tree, so presenting them as modules
produces a map no Django developer would recognise -- the first implementation
emitted 208 modules, almost all named "cross-cutting".

So module *identity* comes from the directory tree, which is what the authors
chose and what readers navigate by, and the graph does what it is good at:
ranking files by centrality, measuring coupling, finding cycles, and surfacing
communities that span modules as a separate class of finding. That last one is
the payoff -- Django's GIS cluster spanning `contrib.gis`, `gis.geos` and
`db.backends` is a genuine architectural fact the tree cannot show -- but it is
reported *alongside* the map rather than as the map.

**Raw imports and derived edges are different rows.** `kind='import'` is the
parser's record of what each file said; `kind='depends'` is the resolver's
output. Keeping them apart is what makes resolution idempotent: re-running
replaces only its own output instead of consuming the facts it reads.

**Zero-byte files are indexed.** An empty `__init__.py` has no content and
decides whether an entire directory tree is importable. Skipping empty files
cost Django 3,249 import edges -- 39% of its internal graph -- because package
directories went unrecognised. Build manifests (`go.mod`) are indexed for the
same reason: the Go module prefix decides whether an import is internal.

**Summaries default to a heuristic, not an LLM.** The heuristic assembles a
description purely from indexed facts -- central files, exported names, a
representative docstring, measured coupling -- so every clause can be trusted
literally. The Anthropic path is implemented but has never run against the live
API in this repo, and is marked unverified in the source until it has.

**The local embedding default is model2vec, not sentence-transformers.**
A distilled static model is a token-lookup plus a mean, so it runs on numpy
alone: no torch, no GPU, one ~30 MB download, and it works offline afterwards.
That fits "local-first" far better than a 2 GB dependency, at a real cost in
quality -- which is why the fusion weight below is not 1.0.

**Fusion weight belongs to the provider, not to the fusion code.** The design
implied one RRF weight per channel. Measured on the Flask suite, the static
model scores MRR 0.708 at weight 1.0 and 0.850 across 0.25-0.4 -- at equal
weight a weak model injects more noise than it resolves. So `default_weight` is
declared by each provider (static 0.3, `voyage-code-3` 1.0, hashing 0.0) and a
provider swap carries its own weight instead of silently inheriting a constant
tuned for a different model.

**Test files carry a prior, not a filter.** Tests repeat the vocabulary of the
code they exercise, so they compete strongly on every lexical query -- two of
ten Flask cases returned a test file at rank 1. Demoting test chunks by 0.8
when the query is not itself about tests took hybrid MRR from 0.850 to 0.950
with no case regressing. A prior rather than a filter, because "how is X
tested" is a real question.

**Rerank and graph expansion are not in M2.** The LLM rerank of §6.2 lands with
synthesis in M4; graph expansion needs the resolved import edges from M3. Both
are hooks in `search()` today, not implementations.

**Eval code is importable; eval data is not.** `runner.py` and `metrics.py` sit
in `repolens/evals/` so `repolens eval` can import them from an installed
package, while cases and run artefacts stay in the top-level `evals/`.

**Ruby and C/C++ are text-indexed, not parsed.** Grammars are available; the
language modules are not written yet. They chunk and search, without structure.

## 13. Decisions worth defending

**SQLite for everything, including vectors.** One file, no daemon, trivially inspectable,
survives a laptop reboot. Brute-force cosine over `float16` is faster than any network
hop at this scale. The `VectorIndex` protocol keeps the upgrade path open.

**Symbol-aware chunks, not fixed windows.** Fixed windows split functions mid-body and
produce citations that point at half a thought. Chunking on the AST is the single
highest-leverage decision in the design.

**RRF over score blending.** Tuned `α·bm25 + β·cosine` weights are a per-repo overfit;
RRF has one parameter and is robust when a retriever fails.

**Skeletons as a first-class context tier.** Most architectural questions are answered by
declarations, not bodies. Elision buys an order of magnitude more files in the window.

**Citation validation as code, not prompt instruction.** "Please cite your sources"
degrades under distribution shift. Parsing and checking against the packed evidence set
doesn't.

**Index every foreign key.** Discovered the hard way: `chunks.symbol_id` and
`symbols.parent_id` had no index, so deleting a file's symbols made SQLite scan
the child table once per deleted row to enforce the FK action. A `--force`
re-index of Django took 247 s instead of 7 s -- invisible on a ten-file test
fixture. `test_every_foreign_key_column_is_indexed` now walks
`PRAGMA foreign_key_list` for every table and fails if any FK column lacks a
leading-column index.

**Deterministic eval metrics gate; judged metrics inform.** Retrieval recall and citation
precision are computable without an LLM — they run in CI on every commit for free. Judged
correctness has variance and belongs on a dashboard, not in a merge gate.
