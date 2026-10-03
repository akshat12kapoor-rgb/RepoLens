# RepoLens

Local-first repository archaeology assistant. Point it at an unfamiliar
codebase; it builds a structural map — modules, dependencies, test coverage —
and answers architectural questions with file-and-line evidence.

Full design: [DESIGN.md](DESIGN.md).

## Status

**M1–M3 complete, M4 partly**: indexing (walk, hash, parse, symbol-aware
chunking, dual FTS5 indexes, incremental re-indexing), retrieval (embeddings
with a content-addressed cache, BM25 + vector search fused with RRF, a
deterministic eval suite), analysis (import resolution, dependency graph,
centrality, cycles, module inference and summaries), and the answering pipeline
(tiered context budgeting, declaration skeletons, synthesis and citation
validation).

The answering pipeline is complete and tested **except that no language model
has ever run through it** — there is no API key in this environment. Retrieval,
packing and citation checking are real and exercised; the prose is produced by a
deterministic stand-in. Test coverage (M5), the eval expansion (M6) and the API
(M7) are not built.

**Indexing** — clean clone of Django (3,381 files, 682k LOC, 41,762 symbols):

| run | time |
|---|---|
| cold index | 4.9 s |
| re-index, nothing changed | 0.17 s |
| re-index, one file edited | 0.28 s |
| `--force` (re-parse everything) | 7.0 s |

**Analysis** — import resolution, the share of in-repo imports mapped to a file:

| repo | imports | internal | resolved | modules | cycles |
|---|---|---|---|---|---|
| Flask 3.0.3 | 644 | 183 | **100%** | 8 | 2 |
| Django | 11,076 | 8,280 | **100%** | 31 | 8 |
| vite | 3,572 | 1,882 | 99% | 43 | 28 |

Analysing Django takes 0.47 s on top of the index.

**Context packing** — per question, on the Flask suite:

| | |
|---|---|
| context used | ~25,800 tokens |
| composition | 80% source, 18% tests, 2% card + module summaries |
| citation recall (gold file cited) | 1.00 |
| context precision (on-target file tokens) | 0.21 |
| unsupported citations | 0 |

Citation precision reads 1.00, but the stand-in model can only cite headings it
was handed — that number measures the plumbing, not a model. What is genuinely
verified is the enforcement, via adversarial stubs that emit hallucinated files
and drifted ranges.

**Retrieval** — 10 hand-written cases against Flask 3.0.3, scored on the ranked
list of distinct files:

| mode | recall@5 | recall@10 | MRR | found@10 |
|---|---|---|---|---|
| lexical | 1.00 | 1.00 | 0.900 | 100% |
| semantic | 0.70 | 1.00 | 0.327 | 100% |
| **hybrid** | **1.00** | **1.00** | **0.950** | **100%** |

Nine of ten cases rank the correct file first. Recall is saturated at this
suite size — MRR is the metric that still discriminates, which is an argument
for more cases, not for celebrating the 1.00s.

## Setup

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -e .
```

Then either `repolens ...` or, equivalently, `PYTHONPATH=. .venv/bin/python -m repolens ...`.

> **macOS + Python 3.14:** if `repolens` fails with `ModuleNotFoundError`, macOS
> has flagged the venv's files hidden and Python 3.14's `site` module now skips
> hidden `.pth` files, so the editable install silently does nothing. Either
> `chflags nohidden .venv/lib/python3.14/site-packages/__editable__*` or just use
> the `python -m repolens` form.

## Usage

```bash
repolens index /path/to/repo --embed   # index, then build embeddings
repolens stats /path/to/repo           # what's in the index
repolens show src/thing.py             # symbols and chunk layout for one file
repolens search "how are retries configured?"        # hybrid retrieval
repolens search "..." --mode lexical --show 5        # one channel, with preview
```

`search` reports which channel found each hit (`chunk#3,symbol#1,vector#7`),
which makes a bad result diagnosable instead of mysterious.

```bash
repolens index /path/to/repo --analyze   # index, then resolve imports and map modules
repolens map /path/to/repo -v            # modules, centrality, cycles, summaries
repolens deps src/flask/sessions.py      # what one file needs, and what needs it
```

`map` names modules from the directory tree and uses the import graph for
centrality, coupling and cycles. Dependency clusters that span several modules
are reported separately — those are the structures the tree cannot show.

```bash
repolens ask "Where are session cookies signed?" /path/to/repo
repolens ask "..." --budget 8000 --expand    # tighter window, one-hop neighbours
```

Every answer is checked before it is returned: citations are parsed and matched
against the exact spans that were packed. A citation to a file that was never
retrieved is stripped and reported; a citation with drifted line numbers is
snapped to the span that was actually shown.

`index` is incremental by default: unchanged files are skipped on `stat` alone,
touched-but-identical files stop at the hash, and only genuinely changed files
are re-parsed. `--force` re-parses everything; `--rehash` disables the stat
fast-path.

The index lives at `<repo>/.repolens/index.db` and never leaves the machine.

## Embeddings

`--provider auto` picks the best available: `voyage-code-3` if `VOYAGE_API_KEY`
is set, otherwise a local model2vec static model (numpy-only inference, no
torch, one ~30 MB download, offline thereafter), otherwise a deterministic
hashing stub so the pipeline always runs — including in CI.

Vectors are cached by content hash, so editing one function re-embeds that
function and nothing else in the file. Each provider declares its own RRF
weight, because a static model and a code-tuned transformer do not deserve the
same vote.

```bash
pip install 'repolens[local]'   # enables the local semantic channel
repolens embed /path/to/repo
```

## Evaluation

```bash
repolens eval run --repo /path/to/flask --tag before
repolens eval compare before after
```

Every metric is deterministic and needs no model call, so the suite runs in
seconds for free and can gate CI. `compare` prints per-metric deltas *and* every
case that moved — an average that improves while two cases regress is not an
improvement.

## Languages

Full parsing (symbols, imports, docstrings): Python, TypeScript, TSX,
JavaScript, Go, Rust, Java.

Everything else — Markdown, config, SQL, HTML, and languages without a grammar
wired up yet (Ruby, C/C++, C#, Kotlin, Swift, PHP) — is chunked and indexed for
lexical search, just without symbol structure.

Adding a language is one file in `repolens/langs/` plus a line in
`registry.py`; nothing else in the system knows languages exist.

## Development

```bash
.venv/bin/python -m pytest
```

131 tests. The ones that matter most are the invariants that fail silently:

- `test_chunk_text_is_the_exact_source_span` — the citation guarantee.
- `test_index.py` — incrementality, and that deletes and edits fully purge the
  full-text indexes rather than leaving stale rows that still answer queries.
- `test_every_foreign_key_column_is_indexed` — a structural check for a failure
  that only shows up at scale (see DESIGN.md §13).
- `test_embed_input_matches_the_cache_key_inputs` — if the embedding input and
  its cache key ever cover different fields, edits silently reuse stale vectors.
- `test_fts_syntax_in_a_query_cannot_escape_into_the_match_expression` — user
  queries are data, not FTS5 syntax.
- `test_empty_init_still_declares_a_package` — an empty `__init__.py` decides
  whether a whole subtree resolves; skipping it cost Django 39% of its graph.
- `test_resolution_is_idempotent` — running analysis twice must not change it.
- `test_chunks_separated_by_a_gap_are_never_merged` — merging two spans across
  unshown lines would make the claimed range a lie.
- `test_packed_bodies_match_the_source_lines_they_claim` — the citation
  invariant, checked end to end against the index.
- `test_ask_strips_a_hallucinated_citation` — an adversarial model naming a file
  that was never retrieved must not get it past the validator.
