"""Query planning: classify a question, then pick how to retrieve for it.

Most questions are "general" and go through plain hybrid search. A few have a
shape where similarity search is the wrong tool -- "what imports X?" has an
exact answer in the import graph, and approximating it with embeddings is how
you get an answer that is right about nine of ten files. The planner's job is to
recognise those shapes cheaply and route them elsewhere.

Classification is regex-first and deterministic: free, instant, testable. A
model classifier exists (`classify_with_model`) but is opt-in, because it adds a
round trip to every question and the regexes already cover the shapes that
change what retrieval does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class Intent(str, Enum):
    LOCATE = "locate"
    EXPLAIN_MODULE = "explain_module"
    TRACE_DEPENDENCY = "trace_dependency"
    COVERAGE = "coverage"
    ARCHITECTURE = "architecture"
    GENERAL = "general"


# Order matters: the first match wins, most specific shape first.
_COVERAGE = re.compile(
    r"\b(untested|un-tested|test coverage|code coverage|coverage of|not (?:covered|tested)"
    r"|(?:lacks?|missing|without|no) tests?|least tested|well[- ]tested"
    r"|(?:what|which) tests?(?: files?| modules?| cases?| suites?)? "
    r"(?:cover|exercise|test|import|use)"
    r"|tests? (?:that )?(?:cover|exercise)"
    r"|(?:lowest|least|worst|best|highest|most) (?:line |test |code )?coverage|line coverage"
    r"|how (?:much|well) .{0,60}\b(?:covered|cover)\b)\b"
    # "Is X tested?" asks whether tests exist; "How is X tested?" asks how, which
    # is an ordinary retrieval question over the test code.
    r"|^\s*(?:is|are|does|do)\b[^?]{1,80}\b(?:tested|covered)\b", re.I)

_TRACE = re.compile(
    r"\b(imported by|who imports|what imports|which (?:files|modules) import"
    r"|(?:what|who|which \w+) depends? on|dependents? of|dependenc(?:y|ies) of"
    r"|what does \S+ (?:import|depend on)|blast radius|what breaks if"
    r"|(?:who|what) (?:uses|calls) |used by|reverse dependenc|imports of)", re.I)

_ARCHITECTURE = re.compile(
    r"\b(architecture|architectural|high[- ]level|overall structure|big picture"
    r"|overview of (?:the )?(?:repo|codebase|project|system)|main components"
    r"|how is (?:the )?(?:repo|codebase|project|code) (?:organi[sz]ed|structured|laid out)"
    r"|what (?:are|is) the (?:main|core|key) (?:modules|packages|parts|components))", re.I)

_EXPLAIN_MODULE = re.compile(
    r"\b(?:explain|describe|summari[sz]e|what (?:does|is)|how does|tell me about)\b"
    r".*\b(?:module|package|subsystem|directory|folder|sub-?package)\b", re.I)

_LOCATE = re.compile(
    r"^\s*(?:where|which (?:file|module|class|function)|what (?:file|module))\b", re.I)

_IMPORTERS = re.compile(
    r"\b(imported by|who imports|what imports|which (?:files|modules) import"
    r"|(?:what|who|which \w+) depends? on|dependents? of|used by|(?:who|what) uses"
    r"|blast radius|what breaks if|reverse dependenc)", re.I)
_IMPORTS = re.compile(
    r"\b(what does \S+ (?:import|depend on|use)|dependenc(?:y|ies) of|imports of"
    r"|what (?:is|are) \S+ dependenc)", re.I)

_BACKTICK = re.compile(r"`([^`\n]+)`")
_PATH = re.compile(r"[\w][\w./-]*\.(?:py|pyi|tsx?|jsx?|go|rs|java)\b")
# A bare directory path ("under src/flask"): has a slash, no extension.
_DIRLIKE = re.compile(r"(?<![\w/.-])[\w.-]+(?:/[\w.-]+)+/?(?![\w.-]*\.(?:py|pyi|tsx?|jsx?|go|rs|java)\b)")
_DOTTED = re.compile(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b")
_AFTER_CUE = re.compile(
    r"\b(?:imports?|imported by|depends? on|dependents? of|dependenc(?:y|ies) of"
    r"|used by|uses|does|of|if|about)\s+(?:the\s+)?(?:module\s+|file\s+)?"
    r"([A-Za-z_][\w./]*)", re.I)
_STOP = frozenset({
    "the", "this", "that", "it", "a", "an", "any", "what", "which", "who", "we",
    "you", "i", "they", "them", "these", "those", "import", "imports", "module",
    "file", "modules", "files", "code", "repo", "codebase", "project", "x", "y",
})


@dataclass
class Plan:
    intent: Intent = Intent.GENERAL
    targets: list[str] = field(default_factory=list)  # repo-relative file paths
    mention: str | None = None  # what the question named, resolved or not
    scope: str | None = None  # a directory prefix a coverage question is limited to
    direction: str = "both"  # importers | imports | both
    expand_graph: bool = False
    note: str | None = None  # why the plan fell back, when it did

    def line(self) -> str:
        bits = [self.intent.value]
        if self.targets:
            bits.append("→ " + ", ".join(self.targets[:3]))
        elif self.scope:
            bits.append(f"→ {self.scope}/")
        elif self.mention:
            bits.append(f"(unresolved: {self.mention})")
        if self.note:
            bits.append(f"[{self.note}]")
        return " ".join(bits)


def classify(question: str) -> Intent:
    if _COVERAGE.search(question):
        return Intent.COVERAGE
    if _TRACE.search(question):
        return Intent.TRACE_DEPENDENCY
    if _ARCHITECTURE.search(question):
        return Intent.ARCHITECTURE
    if _EXPLAIN_MODULE.search(question):
        return Intent.EXPLAIN_MODULE
    if _LOCATE.search(question):
        return Intent.LOCATE
    return Intent.GENERAL


def direction(question: str) -> str:
    # `what does X import` also contains "import", so check the narrower first.
    if _IMPORTS.search(question):
        return "imports"
    if _IMPORTERS.search(question):
        return "importers"
    return "both"


def mentions(question: str) -> list[str]:
    """Things the question names that might be a file or module, best first."""
    found: list[str] = []
    for rx in (_BACKTICK, _PATH, _DIRLIKE, _DOTTED):
        for m in rx.finditer(question):
            text = (m.group(1) if rx is _BACKTICK else m.group(0)).strip(" .,;:?!'\"")
            if text and text not in found:
                found.append(text)
    for m in _AFTER_CUE.finditer(question):
        text = m.group(1).strip(" .,;:?!'\"")
        if text and text.lower() not in _STOP and text not in found:
            found.append(text)
    return found


def resolve(store, repo_id: int, mention: str, *, limit: int = 3) -> list[str]:
    """Map something the user wrote to indexed file paths.

    Tried in order of how sure the match is: exact path, path suffix, dotted
    module, then a bare name. A bare name matches only a *unique* file stem --
    guessing among `utils.py` files would route the question to the wrong graph
    and still read as authoritative.
    """
    conn = store.conn
    text = mention.strip().strip("/")
    if not text:
        return []

    def run(sql: str, *args) -> list[str]:
        return [r[0] for r in conn.execute(sql, (repo_id, *args))]

    exact = run("SELECT path FROM files WHERE repo_id = ? AND path = ?", text)
    if exact:
        return exact
    if "/" in text or re.search(r"\.(?:py|pyi|tsx?|jsx?|go|rs|java)$", text):
        hits = run("SELECT path FROM files WHERE repo_id = ? AND path LIKE ? "
                   "ORDER BY length(path) LIMIT ?", f"%/{text}", limit + 1)
        if 0 < len(hits) <= limit:
            return hits

    # `a.b.c` is a dotted module; `src/flask` is a directory path, and treating
    # it as the module "src.flask" resolved it to src/flask/__init__.py.
    dotted = text.replace(".", "/")
    for tail in (() if "/" in text else
                 (f"{dotted}.py", f"{dotted}/__init__.py", f"{dotted}.ts", f"{dotted}.go",
                  f"{dotted}.rs", f"{dotted}/index.ts", f"{dotted}/index.js")):
        hits = run("SELECT path FROM files WHERE repo_id = ? AND (path = ? OR path LIKE ?) "
                   "ORDER BY length(path) LIMIT ?", tail, f"%/{tail}", 2)
        if len(hits) == 1:
            return hits

    # A bare name is only a guess at a file when it is *just* a name. "src/flask"
    # has a directory shape; matching its last component to `flask/__init__.py`
    # sent a package-scoped question to a single file.
    stem = text.rsplit("/", 1)[-1]
    if "/" not in text and re.fullmatch(r"[A-Za-z_]\w*", stem):
        hits = run(
            "SELECT path FROM files WHERE repo_id = ? AND is_test = 0 AND "
            "(path LIKE ? OR path LIKE ? OR path LIKE ?) LIMIT 3",
            f"%/{stem}.%", f"{stem}.%", f"%/{stem}/__init__.%")
        if len(hits) == 1:
            return hits
    return []


def resolve_dir(store, repo_id: int, mention: str) -> str | None:
    """A directory the mention names, if exactly one does.

    Matches the full path or its last component ("retrieve" -> src/x/retrieve).
    Several directories sharing a name is ambiguous, and a coverage question
    scoped to the wrong one would still read as authoritative.
    """
    want = mention.strip().strip("/").lower()
    if not want or not re.fullmatch(r"[\w./-]+", want):
        return None
    dirs: set[str] = set()
    for row in store.conn.execute("SELECT path FROM files WHERE repo_id = ?", (repo_id,)):
        parts = row[0].split("/")[:-1]
        for i in range(1, len(parts) + 1):
            dirs.add("/".join(parts[:i]))
    hits = sorted(d for d in dirs if d.lower() == want or d.lower().rsplit("/", 1)[-1] == want)
    exact = [d for d in hits if d.lower() == want]
    pool = exact or hits
    return pool[0] if len(pool) == 1 else None


def plan(store, repo_id: int, question: str, *, intent: Intent | None = None) -> Plan:
    intent = intent or classify(question)
    # `locate` could reasonably expand one hop (DESIGN 6.1), but that measured
    # as no change on the Flask suite, so it stays off until something shows it
    # helps -- the same reasoning that keeps `--expand` opt-in.
    p = Plan(intent=intent)

    if intent == Intent.COVERAGE:
        from repolens.core.analyze import coverage as CV

        if not CV.has_data(store, repo_id):
            p.note = "no coverage data yet; run `repolens index --analyze` first"
            return p
        for cand in mentions(question):
            resolved = resolve(store, repo_id, cand)
            if resolved:
                p.targets, p.mention = resolved, cand
                break
            scope = resolve_dir(store, repo_id, cand)
            if scope:
                p.scope, p.mention = scope, cand
                break
        return p

    if intent in (Intent.TRACE_DEPENDENCY, Intent.EXPLAIN_MODULE):
        p.direction = direction(question)
        cands = mentions(question)
        p.mention = cands[0] if cands else None
        for cand in cands:
            resolved = resolve(store, repo_id, cand)
            if resolved:
                p.targets, p.mention = resolved, cand
                break
        if intent == Intent.TRACE_DEPENDENCY and not p.targets:
            p.note = "no indexed file matched; answering from retrieval"
    return p


# -- optional model classifier --------------------------------------------------

_CLASSIFY_SYSTEM = (
    "Classify a question about a codebase into exactly one label. Reply with the "
    "label only.\n"
    "locate: where something is defined or handled\n"
    "explain_module: how a package/directory/subsystem works\n"
    "trace_dependency: what imports / depends on / is used by a file or module\n"
    "coverage: what is tested or untested\n"
    "architecture: overall structure of the repository\n"
    "general: anything else"
)


def classify_with_model(model, question: str) -> Intent:
    """One cheap call for questions the regexes call `general`. Never raises:
    a bad reply or a failed call is just `general`, the safe default."""
    try:
        reply = model.complete(_CLASSIFY_SYSTEM, question, 16).strip().lower()
    except Exception:
        return Intent.GENERAL
    for intent in Intent:
        if intent.value in reply:
            return intent
    return Intent.GENERAL
