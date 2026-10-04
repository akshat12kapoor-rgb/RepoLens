"""Test coverage: what is tested, what is not, and what matters most.

Two independent signals:

  static   which test files import a source file -- directly, through a
           re-export, or because a test uses a subclass of something it defines.
           Always available, needs no test run, and says only that a
           test *reaches* the file, not how much of it runs.
  dynamic  line rates from a Cobertura XML or lcov report, when one exists.

The number worth having is not a percentage but the join: central files that
nothing tests. So the ranking is  centrality x untested fraction , where the
untested fraction is the measured line gap when a report covers the file and
otherwise 1 (no test links to it) or 0 (some test does). That is a definition
rather than a tuned weight, and the output always shows which signal a row
rests on.

Re-exports matter. Tests rarely import `pkg/app.py`; they `from pkg import
App`, which lands on `pkg/__init__.py`. Counting only direct imports would call
the most central file in the repo untested, so names are followed through
`__init__` re-exports, and a bare `import pkg` is resolved by the `pkg.Name`
attributes the test actually uses.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import NamedTuple
from pathlib import Path

DERIVED = "depends"
MAX_REEXPORT_DEPTH = 3
MAX_INHERITANCE_DEPTH = 4
REPORT_NAMES = ("coverage.xml", "lcov.info", "coverage/lcov.info",
                "coverage/cobertura-coverage.xml", "build/coverage.xml")

LineData = dict[str, tuple[list[int], list[int]]]  # name -> (executable, covered)


# -- static -------------------------------------------------------------------


@dataclass
class StaticStats:
    source_files: int = 0
    tested: int = 0
    untested: int = 0
    test_files: int = 0

    def line(self) -> str:
        return (f"{self.tested}/{self.source_files} source files linked to a test "
                f"({self.untested} untested)")


def code_files(conn: sqlite3.Connection, repo_id: int) -> list[sqlite3.Row]:
    """Non-test, non-generated files that declare something worth testing.

    A file with no symbols (an empty `__init__.py`, a README, a config) cannot
    be "untested" in any useful sense, and listing it would bury real gaps.
    """
    return conn.execute(
        "SELECT f.id, f.path, f.loc FROM files f WHERE f.repo_id = ? AND f.is_test = 0 "
        "AND f.is_generated = 0 AND f.parse_ok = 1 "
        "AND EXISTS (SELECT 1 FROM symbols s WHERE s.file_id = f.id) ORDER BY f.path",
        (repo_id,),
    ).fetchall()


class Edge(NamedTuple):
    dst: int
    names: list[str]
    module: str
    raw: str


def _edges(conn, repo_id: int) -> dict[int, list[Edge]]:
    """Resolved import edges, with every name imported from the target.

    The derived edge table keeps one row per (file, target, module): four
    `from .scaffold import ...` statements collapse into one row that records
    only the first statement's names. Re-export and inheritance tracing need all
    of them, so names and raw text are rebuilt from the parser's per-statement
    rows, which are complete.
    """
    statements: dict[tuple[int, str], tuple[list[str], list[str]]] = {}
    for row in conn.execute(
        "SELECT src_file, module, names, raw FROM edges WHERE repo_id = ? AND kind = 'import'",
        (repo_id,),
    ):
        try:
            names = json.loads(row["names"]) if row["names"] else []
        except json.JSONDecodeError:
            names = []
        bucket = statements.setdefault((int(row["src_file"]), row["module"] or ""), ([], []))
        bucket[0].extend(names)
        bucket[1].append(row["raw"] or "")

    out: dict[int, list[Edge]] = {}
    for row in conn.execute(
        "SELECT src_file, dst_file, names, module, raw FROM edges "
        "WHERE repo_id = ? AND kind = ? AND dst_file IS NOT NULL", (repo_id, DERIVED)
    ):
        src, module = int(row["src_file"]), row["module"] or ""
        names, raws = statements.get((src, module), (None, None))
        if names is None:  # no raw rows (hand-built index): fall back to the derived row
            try:
                names = json.loads(row["names"]) if row["names"] else []
            except json.JSONDecodeError:
                names = []
            raws = [row["raw"] or ""]
        out.setdefault(src, []).append(
            Edge(int(row["dst_file"]), sorted(set(names)), module, "\n".join(raws)))
    return out


def _through_reexports(edges, start: int, names: set[str]) -> set[int]:
    """Files that `start` re-exports `names` from, followed a few levels deep."""
    found: set[int] = set()
    frontier = [(start, 0)]
    seen = {start}
    while frontier:
        file_id, depth = frontier.pop()
        if depth >= MAX_REEXPORT_DEPTH:
            continue
        for dst, imported, _, _ in edges.get(file_id, []):
            if dst in seen:
                continue
            if "*" in imported or (names & set(imported)):
                found.add(dst)
                seen.add(dst)
                frontier.append((dst, depth + 1))
    return found


def _attribute_names(conn, test_id: int, package: str) -> set[str]:
    """`pkg.Name` attributes a test uses after a bare `import pkg`."""
    text = "\n".join(r[0] for r in conn.execute(
        "SELECT text FROM chunks WHERE file_id = ?", (test_id,)))
    return set(re.findall(rf"\b{re.escape(package)}\.([A-Za-z_]\w*)", text))


_ALIAS = re.compile(r"\b(\w+)\s+as\s+(\w+)")


def _base_names(signature: str) -> list[str]:
    """Base classes in `class X(A, mod.B[T], metaclass=M):`, by their last name."""
    start, end = signature.find("("), signature.rfind(")")
    if start < 0 or end < start:
        return []
    bases, depth, current = [], 0, ""
    for ch in signature[start + 1:end] + ",":
        depth += ch in "[("
        depth -= ch in "])"
        if ch == "," and depth == 0:
            token = current.strip()
            current = ""
            if token and "=" not in token:
                bases.append(re.sub(r"\[.*$", "", token).rsplit(".", 1)[-1].strip())
        else:
            current += ch
    return [b for b in bases if b and b != "object"]


def _base_providers(conn, edges, file_id: int) -> set[int]:
    """Files that define the base classes of the classes in `file_id`.

    A base is matched to an import by name *or alias* -- the index keeps the
    original name and leaves `X as Y` only in the raw statement, and renaming a
    base on import (`Blueprint as SansioBlueprint`) is exactly how a subclass
    with the same name as its parent is written.
    """
    bases = set()
    for row in conn.execute(
        "SELECT signature FROM symbols WHERE file_id = ? AND kind = 'class'", (file_id,)):
        bases.update(_base_names(row[0] or ""))
    if not bases:
        return set()
    found = set()
    for dst, names, _, raw in edges.get(file_id, []):
        aliases = {orig: alias for orig, alias in _ALIAS.findall(raw)}
        local = {aliases.get(n, n) for n in names}
        if bases & local:
            found.add(dst)
    return found


def _inherit(conn, edges, linked: dict[int, set[int]], sources: set[int]) -> None:
    """A test that exercises a subclass exercises the code it inherits.

    Flask's tests build `Flask(...)` and never import `sansio/app.py`, yet that
    base class runs in every one of them. Credit flows from a tested file to the
    files defining its base classes, through a few levels of inheritance.
    """
    for file_id in list(linked):
        frontier, seen = [(file_id, 0)], {file_id}
        while frontier:
            current, depth = frontier.pop()
            if depth >= MAX_INHERITANCE_DEPTH:
                continue
            for provider in _base_providers(conn, edges, current):
                if provider in seen:
                    continue
                seen.add(provider)
                if provider in sources:
                    linked.setdefault(provider, set()).update(linked[file_id])
                frontier.append((provider, depth + 1))


def static_links(store, repo_id: int) -> dict[int, set[int]]:
    """source file id -> ids of test files that reach it."""
    conn = store.conn
    edges = _edges(conn, repo_id)
    tests = {int(r["id"]) for r in conn.execute(
        "SELECT id FROM files WHERE repo_id = ? AND is_test = 1", (repo_id,))}
    sources = {int(r["id"]) for r in code_files(conn, repo_id)}
    linked: dict[int, set[int]] = {}

    for test_id in tests:
        for dst, names, module, _ in edges.get(test_id, []):
            reached = {dst}
            wanted = set(names)
            if not wanted and module:
                wanted = _attribute_names(conn, test_id, module.split(".")[0])
            if wanted:
                reached |= _through_reexports(edges, dst, wanted)
            for file_id in reached & sources:
                linked.setdefault(file_id, set()).add(test_id)
    _inherit(conn, edges, linked, sources)
    return linked


def compute_static(store, repo_id: int) -> StaticStats:
    conn = store.conn
    files = code_files(conn, repo_id)
    paths = {int(r["id"]): r["path"] for r in conn.execute(
        "SELECT id, path FROM files WHERE repo_id = ?", (repo_id,))}
    linked = static_links(store, repo_id)

    conn.execute("BEGIN")
    try:
        for row in files:
            testers = sorted(paths[t] for t in linked.get(int(row["id"]), ()))
            conn.execute(
                "INSERT INTO coverage(file_id, static_testers, source) VALUES (?, ?, 'static') "
                "ON CONFLICT(file_id) DO UPDATE SET static_testers = excluded.static_testers",
                (int(row["id"]), json.dumps(testers)))
        # A file that stopped being code (or vanished) must not keep a stale row.
        keep = [int(r["id"]) for r in files]
        marks = ",".join("?" * len(keep)) or "NULL"
        conn.execute(
            "DELETE FROM coverage WHERE file_id IN (SELECT id FROM files WHERE repo_id = ?) "
            f"AND file_id NOT IN ({marks})", (repo_id, *keep))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    tested = sum(1 for r in files if linked.get(int(r["id"])))
    return StaticStats(source_files=len(files), tested=tested,
                       untested=len(files) - tested,
                       test_files=len({t for ts in linked.values() for t in ts}))


# -- dynamic ------------------------------------------------------------------


@dataclass
class DynamicStats:
    fmt: str = ""
    matched: int = 0
    unmatched: list[str] = field(default_factory=list)

    def line(self) -> str:
        extra = (f", {len(self.unmatched)} report entries matched no indexed file"
                 if self.unmatched else "")
        return f"{self.fmt}: line rates for {self.matched} files{extra}"


def _ranges(lines: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for n in sorted(set(lines)):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return out


def parse_cobertura(path: Path) -> tuple[LineData, list[str]]:
    """({reported filename: (executable lines, covered lines)}, <source> roots)."""
    root = ET.parse(path).getroot()
    sources = [s.text.strip() for s in root.iter("source") if s.text and s.text.strip()]
    total: dict[str, set[int]] = {}
    hit: dict[str, set[int]] = {}
    for cls in root.iter("class"):
        name = cls.get("filename")
        if not name:
            continue
        for line in cls.iter("line"):
            number = int(line.get("number", 0))
            if number:
                total.setdefault(name, set()).add(number)
                if int(float(line.get("hits", 0))) > 0:
                    hit.setdefault(name, set()).add(number)
    return ({n: (sorted(t), sorted(hit.get(n, ()))) for n, t in total.items()}, sources)


def parse_lcov(path: Path) -> LineData:
    out: LineData = {}
    current = None
    total: set[int] = set()
    hit: set[int] = set()
    for raw in path.read_text(errors="replace").splitlines():
        if raw.startswith("SF:"):
            current, total, hit = raw[3:].strip(), set(), set()
        elif raw.startswith("DA:") and current:
            parts = raw[3:].split(",")
            if len(parts) >= 2:
                number = int(parts[0])
                total.add(number)
                if int(float(parts[1])) > 0:
                    hit.add(number)
        elif raw.startswith("end_of_record") and current:
            out[current] = (sorted(total), sorted(hit))
            current = None
    return out


def detect_format(path: Path) -> str:
    head = path.read_text(errors="replace")[:2000]
    if head.lstrip().startswith("<"):
        return "cobertura"
    if "SF:" in head or "TN:" in head:
        return "lcov"
    raise ValueError(f"{path}: not a Cobertura XML or lcov report")


def _resolve_name(name: str, sources: list[str], root: Path,
                  by_path: dict[str, int]) -> str | None:
    """Map a path as the report spelled it to an indexed, repo-relative path."""
    root = Path(root).resolve()
    for cand in [name, *(str(Path(src) / name) for src in sources)]:
        p = Path(cand)
        if p.is_absolute():
            try:
                cand = p.resolve().relative_to(root).as_posix()
            except ValueError:
                cand = p.as_posix()
        cand = cand.replace("\\", "/")
        while cand.startswith("./"):
            cand = cand[2:]
        if cand in by_path:
            return cand
    # Last resort: a unique path-suffix match. Ambiguity is a skip, not a guess.
    tail = name.replace("\\", "/").lstrip("./")
    matches = [p for p in by_path if p == tail or p.endswith("/" + tail)]
    return matches[0] if len(matches) == 1 else None


def ingest(store, repo_id: int, root: Path, report: Path,
           fmt: str | None = None) -> DynamicStats:
    fmt = fmt or detect_format(report)
    sources: list[str] = []
    if fmt == "cobertura":
        data, sources = parse_cobertura(report)
    elif fmt == "lcov":
        data = parse_lcov(report)
    else:
        raise ValueError(f"unknown coverage format {fmt!r}")

    conn = store.conn
    by_path = {r["path"]: int(r["id"]) for r in code_files(conn, repo_id)}
    ignorable = {r["path"] for r in conn.execute(
        "SELECT path FROM files WHERE repo_id = ? AND is_test = 1", (repo_id,))}
    stats = DynamicStats(fmt=fmt)

    conn.execute("BEGIN")
    try:
        # A new report replaces the old one wholesale: stale line rates for
        # files the new run no longer measures would read as current.
        conn.execute(
            "UPDATE coverage SET line_rate = NULL, covered_lines = NULL, source = 'static' "
            "WHERE file_id IN (SELECT id FROM files WHERE repo_id = ?)", (repo_id,))
        for name, (total, hit) in data.items():
            path = _resolve_name(name, sources, root, by_path)
            if path is None:
                if _resolve_name(name, sources, root, {p: 0 for p in ignorable}) is None:
                    stats.unmatched.append(name)  # test files are expected; others are not
                continue
            if not total:
                continue
            conn.execute(
                "INSERT INTO coverage(file_id, static_testers, line_rate, covered_lines, source) "
                "VALUES (?, '[]', ?, ?, ?) ON CONFLICT(file_id) DO UPDATE SET "
                "line_rate = excluded.line_rate, covered_lines = excluded.covered_lines, "
                "source = excluded.source",
                (by_path[path], len(hit) / len(total), json.dumps(_ranges(hit)), fmt))
            stats.matched += 1
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return stats


def find_report(root: Path) -> Path | None:
    for name in REPORT_NAMES:
        candidate = Path(root) / name
        if candidate.is_file():
            return candidate
    return None


def run_tests(root: Path, *, timeout: int = 900) -> Path:
    """Run the repo's own test suite under coverage.py and write coverage.xml.

    This executes the target repository's code. It only happens when the user
    asks for `coverage --run`, and needs `coverage` installed in this interpreter.
    `--source=.` makes never-imported files report 0% instead of being silently
    absent, which would otherwise read as "not measured" rather than "untested".
    """
    root = Path(root)
    base = [sys.executable, "-m", "coverage"]
    probe = subprocess.run(base + ["--version"], capture_output=True, text=True)
    if probe.returncode != 0:
        raise RuntimeError("coverage.py is not installed: pip install 'repolens[coverage]'")
    run = subprocess.run(base + ["run", "--source=.", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                         cwd=root, capture_output=True, text=True, timeout=timeout)
    out = root / "coverage.xml"
    xml = subprocess.run(base + ["xml", "-o", str(out)], cwd=root,
                         capture_output=True, text=True)
    if xml.returncode != 0 or not out.is_file():
        tail = (run.stdout + run.stderr).strip().splitlines()[-5:]
        raise RuntimeError("no coverage data was produced:\n" + "\n".join(tail))
    return out


# -- risk ranking ---------------------------------------------------------------


@dataclass
class Risk:
    path: str
    module: str
    pagerank: float
    fan_in: int
    testers: list[str]
    line_rate: float | None
    source: str
    risk: float

    @property
    def untested(self) -> bool:
        """Measured at 0% of lines, or (with no measurement) no test links to it."""
        return self.line_rate == 0.0 if self.line_rate is not None else not self.testers

    @property
    def partial(self) -> bool:
        return self.line_rate is not None and 0.0 < self.line_rate < 1.0

    @property
    def status(self) -> str:
        if self.line_rate is not None:
            return f"{self.line_rate:.0%} of lines covered ({self.source})"
        if self.testers:
            return f"imported by {len(self.testers)} test file(s); no line data"
        return "no test imports it (static)"


def risk_report(store, repo_id: int, *, prefix: str | None = None,
                limit: int | None = 20) -> list[Risk]:
    rows = store.conn.execute(
        "SELECT f.path, COALESCE(m.name, '') AS module, COALESCE(fm.pagerank, 0) AS pr, "
        "COALESCE(fm.fan_in, 0) AS fan_in, c.static_testers, c.line_rate, c.source "
        "FROM files f JOIN coverage c ON c.file_id = f.id "
        "LEFT JOIN file_metrics fm ON fm.file_id = f.id "
        "LEFT JOIN module_members mm ON mm.file_id = f.id "
        "LEFT JOIN modules m ON m.id = mm.module_id "
        "WHERE f.repo_id = ?", (repo_id,)).fetchall()
    out = []
    for r in rows:
        if prefix and not (r["path"] == prefix or r["path"].startswith(prefix.rstrip("/") + "/")):
            continue
        testers = json.loads(r["static_testers"] or "[]")
        gap = (1.0 - r["line_rate"]) if r["line_rate"] is not None else (0.0 if testers else 1.0)
        out.append(Risk(path=r["path"], module=r["module"], pagerank=r["pr"],
                        fan_in=r["fan_in"], testers=testers, line_rate=r["line_rate"],
                        source=r["source"] or "static", risk=r["pr"] * gap))
    out.sort(key=lambda x: (-x.risk, x.path))
    return out[:limit] if limit else out


@dataclass
class Agreement:
    """How well the static signal predicts the measured one, on files that have both."""

    linked_n: int = 0
    linked_mean: float = 0.0
    unlinked_n: int = 0
    unlinked_mean: float = 0.0

    def line(self) -> str:
        return (f"files a test imports average {self.linked_mean:.0%} line coverage "
                f"(n={self.linked_n}); files none imports average "
                f"{self.unlinked_mean:.0%} (n={self.unlinked_n})")


def agreement(store, repo_id: int) -> Agreement | None:
    rows = store.conn.execute(
        "SELECT c.static_testers, c.line_rate FROM coverage c JOIN files f ON f.id = c.file_id "
        "WHERE f.repo_id = ? AND c.line_rate IS NOT NULL", (repo_id,)).fetchall()
    linked = [r["line_rate"] for r in rows if json.loads(r["static_testers"] or "[]")]
    unlinked = [r["line_rate"] for r in rows if not json.loads(r["static_testers"] or "[]")]
    if not linked or not unlinked:
        return None
    return Agreement(len(linked), sum(linked) / len(linked),
                     len(unlinked), sum(unlinked) / len(unlinked))


def split(rows: list[Risk]) -> tuple[list[Risk], list[Risk]]:
    """(untested by centrality, partially covered by centrality x uncovered share).

    One merged list let a 92%-covered hub outrank files nothing tests at all,
    because its centrality is large -- accurate arithmetic, misleading answer to
    "what is untested and central?". Untested is a category; partial coverage is
    a degree, so they are answered separately.
    """
    untested = sorted((r for r in rows if r.untested), key=lambda r: (-r.pagerank, r.path))
    partial = sorted((r for r in rows if r.partial), key=lambda r: (-r.risk, r.path))
    return untested, partial


def has_data(store, repo_id: int) -> bool:
    return bool(store.conn.execute(
        "SELECT 1 FROM coverage c JOIN files f ON f.id = c.file_id WHERE f.repo_id = ? LIMIT 1",
        (repo_id,)).fetchone())


def has_dynamic(store, repo_id: int) -> bool:
    return bool(store.conn.execute(
        "SELECT 1 FROM coverage c JOIN files f ON f.id = c.file_id "
        "WHERE f.repo_id = ? AND c.line_rate IS NOT NULL LIMIT 1", (repo_id,)).fetchone())
