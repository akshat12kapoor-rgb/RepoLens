# RepoLens

Local-first repository archaeology assistant. Point it at an unfamiliar
codebase; it builds a structural map — modules, dependencies, test coverage —
and answers architectural questions with file-and-line evidence.

Full design: [DESIGN.md](DESIGN.md).

## Status

**M1–M5 built**: indexing (walk, hash, parse, symbol-aware chunking, dual FTS5
indexes, incremental re-indexing), retrieval (embeddings with a content-addressed
cache, BM25 + vector search fused with RRF, a deterministic eval suite), analysis
(import resolution, dependency graph, centrality, cycles, module inference and
summaries), the answering pipeline (tiered context budgeting, declaration
skeletons, synthesis and citation validation), a query planner with graph and
coverage routes, and test coverage (static test links, Cobertura/lcov ingestion,
risk ranking). The eval expansion (M6) and the API (M7) are not built.

**What is and is not proven.** A real model (Gemini) has run through `ask`, and
there is now an answer-quality eval that scores correctness, not just citations
(see "Answer-quality eval"). The free Gemini tier allows ~20 requests/day per
model, so the eval suite has been run only partially on any one model, and the
numbers below say how many cases each rests on. The Anthropic client has still
never run against the live API.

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

The figures above were taken with the stand-in model, which can only cite
headings it was handed — so they measure the plumbing, not a model. What is
genuinely verified is the enforcement, via adversarial stubs that emit
hallucinated files and drifted ranges.

**Answering with a real model** — one question, `gemini-3.8-flash`, against this
repo's own index: *"How does RepoLens validate citations in an answer?"* The
answer described the validator's three outcomes and the re-ask rule; I checked
its stated constants and branches against the source and they matched. 5
citations, all exact, 0 unsupported; ~13k tokens in, 13 s. That is a smoke test,
not a benchmark. Note that precision here only says a citation points at real
code that was shown — a wrong answer can still cite correctly (an earlier run
against a stale index did exactly that).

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

The index lives at `<repo>/.repolens/index.db` and never leaves the machine. It is
derived data: if its schema no longer matches the code (checked by hash), it is
discarded with a notice and rebuilt on the next `index`.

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

## Planning and rerank

`ask` classifies the question by shape (`--plan rules`, the default; `llm` adds
a model classifier for questions the regexes leave as `general`; `off` disables).

| shape | route |
|---|---|
| `trace_dependency` ("what imports X?") | answered from the resolved import graph: exact importer / dependency list, with each import statement quoted as a citable span |
| `architecture` | every module summary plus the most central files |
| `explain_module` | the module summary plus its most central members |
| `coverage` ("what is untested?", "is X tested?") | answered from the coverage table: untested files by centrality, partially-covered files separately, a per-module rollup, and for a named file the tests that reach it, with the import quoted |
| everything else | ordinary hybrid search |

A target that cannot be resolved to exactly one indexed file (an ambiguous
`utils.py`, an unknown name) is never guessed: the question falls back to
retrieval and says why. `What imports flask.sessions?` returned the same six
importers as grep on Flask 3.0.3.

`--rerank` makes one model call that regrades the top 50 candidates, then
packs from the new order. It only reorders (never adds candidates) and fails
open to the original order on any error.

**What is and is not measured.** The rerank ran on the Flask suite with
`gemini-3.8-flash`, but the free tier's 20-requests/day cap cut it short: **3 of
10 cases were graded**, the other 7 fell back. Of those 3, one improved (MRR
0.5 → 1.0) and two were already at 1.0 — an apparent suite MRR of 0.95 → 1.00
is that single case. Treat it as "works and did not hurt", not as a measured
gain. Graph expansion for `locate` showed no change on the suite and stays
off. Regex classification agrees with the suite's hand labels on 4 of 10
cases; the others are labelled `locate` for questions that do not start with
"where", which the planner leaves as `general` — the safe default, but a
reminder the labels are loose. No answer-quality eval exists for the routes.

## Coverage

```bash
repolens coverage /path/to/repo                    # static links (and any report found)
repolens coverage /path/to/repo --report coverage.xml   # Cobertura XML or lcov
repolens coverage /path/to/repo --run              # run its tests under coverage.py (executes its code)
```

Two signals, kept distinct in every answer:

- **Static** (always available): a test "reaches" a source file if it imports
  it, imports a name that `__init__.py` re-exports from it, uses `pkg.Name`
  after `import pkg`, or uses a subclass of something it defines. This says a
  test reaches the file — not how much of it runs.
- **Measured**: line rates from a Cobertura/lcov report (`coverage.xml` or
  `lcov.info` lying in the repo root is picked up by `index --analyze`).

The ranking is **untested** (a category, ranked by centrality) and, separately,
**partially covered** (centrality × uncovered share). One merged list put a
92%-covered hub above files nothing tests, which is correct arithmetic and a
misleading answer.

**Checked against ground truth.** On Flask 3.0.3 I ran its real test suite under
coverage.py (475 passing, 4 failing on Python 3.14) and compared. Tests there
mostly `import flask`, not the modules, so a direct-imports-only check called
the core untested; following re-exports, aliases and inheritance fixed that. The
final static result for `src/flask/`: **22 of 22 source files linked to a test,
matching the measured data (every file ≥ 77% of lines)**. Two bugs surfaced on
the way and are covered by tests: the derived import-edge table keeps only the
first statement per (file, module), so names had to be rebuilt from the raw
rows, and `X as Y` aliases survive only in the raw statement. On RepoLens itself
the measured numbers match `coverage report` exactly.

**Limits, stated plainly.**

- *"Untested" from static means "no test imports it", not "never runs".* Flask's
  `examples/tutorial/flaskr/auth.py` is reported as untested, yet
  `examples/tutorial/tests/test_auth.py` exercises it through HTTP requests and
  blueprint registration without importing it. Code reached by registration or
  dispatch (blueprints, routes, plugins, dependency injection) is invisible to an
  import graph. The route says this in the context it hands the model; a model
  can still overstate it, as one did in a smoke test.
- Static can only be checked against what a test run exercised. I ran Flask's
  `tests/`, not `examples/*/tests`, so the example files have no ground truth
  here, and "22 of 22" is a claim about `src/flask/` only.
- Static is a link, not an extent; and symbol-level refinement (DESIGN §5.3) is
  not built. With a real report, the numbers are measured and the caveat above
  does not apply to the files the report lists.

## Models

`ask --model auto` uses the first provider with a key set: Anthropic
(`ANTHROPIC_API_KEY`), then Gemini (`GEMINI_API_KEY`, has a free tier), then the
deterministic stand-in. Pick one explicitly with `--model anthropic|gemini|echo`.
Keys are read from the environment or from a `.env` file in the working
directory (gitignored; real environment variables win). Packed context —
real source — is sent to whichever hosted provider you choose; the index itself
never leaves the machine.

The Anthropic client has still never run against the live API.

## Answer-quality eval

```bash
repolens eval answers --repo /path/to/flask --model gemini --budget 12000 --plan rules
repolens eval answers --repo ... --replay          # no model calls: score recorded replies (CI-safe)
repolens eval answers-compare before after         # metric deltas + every case that flipped
```

Citation precision cannot tell a right answer from a fluent wrong one that cites
real code, so `evals/cases/flask_answers.yaml` lists, per question, facts a
correct answer must state, traps it must not fall into, exact file sets for
"what imports X" questions (grepped, not generated), and a question the repo
cannot answer (the right response is to say so). Scoring is deterministic string
and set matching — blunt, but free, repeatable, and not a model's opinion. The
claim-support check requires identifiers an answer backticks beside a citation to
appear in the cited lines, which is what catches "right file, wrong claim".

Replies are cached by a hash of the whole prompt (`evals/cache/`), so a run
resumes after a rate limit, re-scoring is free, and any change to packing or
ranking changes the key rather than reusing a stale reply.

The stand-in model scores **0/10** while its citation precision is 1.00 on every
case — the gap the old metric hid.

**Real-model results — partial, and small.** The free Gemini tier is ~20
requests/day per model, with transient 503s, so no model has run all 10 cases.
"Ran" is the number of cases that got an answer; failed calls are not counted as
wrong answers.

| model | planning | ran | pass | notes |
|---|---|---|---|---|
| stand-in (`echo`) | off | 10/10 | 0 | citation precision 1.00 throughout |
| gemini-3.8-flash | off | 5/10 | 4 | miss: *what imports sessions* (file recall 0.83); claim support 1.00 over 51 claims |
| gemini-3.7-flash | off | 6/10 | 5 | same miss (file recall 0.67); claim support 1.00 over 44 claims |
| gemini-3.6-flash | off → **rules** | 3/3 | 1 → **3** | the two import-graph questions; file recall 0.17 → 1.00, +55 tokens |

What this supports: every model that ran got the fact questions right, no
citation was unsupported, and *without* the graph route the model misses importers
and cannot list a file's own imports, while *with* it both are exact. What it
does not: the fact questions rest on 3–6 cases per model, the planning result on
two questions, abstention on one; the cases were written by the author of the
system, and one (*view-return-to-response*) was loosened after seeing both models
fail it the same way — I judged it over-specific (it required naming the caller
of `make_response`), and the change is recorded in the YAML, but it is a
post-hoc edit. There is no coverage-question case in the suite yet: the coverage
route has deterministic tests and one real-model smoke test, not a graded eval.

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

260 tests. The ones that matter most are the invariants that fail silently:

- `test_chunk_text_is_the_exact_source_span` — the citation guarantee.
- `test_index.py` — incrementality, and that deletes and edits fully purge the
  full-text indexes rather than leaving stale rows that still answer queries.
- `test_a_stale_schema_rebuilds_the_index_instead_of_crashing` — an old index
  must never be half-used; it caused a "no column" crash deep in `analyze`.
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
