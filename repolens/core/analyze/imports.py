"""Import resolution: turning what the source *said* into edges between files.

Resolution is best-effort and records its own confidence. A dependency graph
that silently guesses is worse than one that admits which edges are certain, so
anything heuristic is marked, and anything that leaves the repo becomes an
external edge rather than being dropped -- the third-party surface area is a
useful answer in its own right.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from repolens.langs.registry import is_indexable

# Two edge kinds share the table. 'import' rows are the parser's raw record of
# what each file said and are never rewritten here; 'depends' rows are this
# module's derived output. Keeping them apart is what makes resolution
# idempotent -- re-running reads the same inputs and replaces only its own
# output, instead of consuming the facts it depends on.
RAW = "import"
DERIVED = "depends"

# Confidence levels. 1.0 means the language's own rules resolved it exactly.
EXACT = 1.0
HEURISTIC = 0.7
AMBIGUOUS = 0.5


@dataclass
class FileRow:
    id: int
    path: str
    lang: str


@dataclass
class ResolutionStats:
    total: int = 0
    internal: int = 0
    external: int = 0
    unresolved: int = 0
    by_lang: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def internal_rate(self) -> float:
        resolvable = self.internal + self.unresolved
        return self.internal / resolvable if resolvable else 1.0

    def line(self) -> str:
        return (
            f"{self.total} imports · {self.internal} internal · "
            f"{self.external} external · {self.unresolved} unresolved "
            f"({self.internal_rate:.0%} of in-repo imports resolved)"
        )


def _dirname(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def _join(base: str, rel: str) -> str:
    """POSIX join + normalise, staying repo-relative."""
    parts = [p for p in base.split("/") if p] if base else []
    for piece in rel.split("/"):
        if piece in ("", "."):
            continue
        if piece == "..":
            if parts:
                parts.pop()
        else:
            parts.append(piece)
    return "/".join(parts)


# -- Python -------------------------------------------------------------------


class PythonResolver:
    """Maps dotted module paths to files using the package layout on disk.

    Source roots are discovered rather than configured: a directory holding
    `__init__.py` whose parent does not is a top-level package, which makes
    `src/` layouts, flat layouts and nested test packages all work without a
    per-repo setting.
    """

    EXTS = (".py", ".pyi")

    def __init__(self, files: list[FileRow]):
        self.by_module: dict[str, str] = {}
        self.ambiguous: set[str] = set()
        py = [f for f in files if f.path.endswith(self.EXTS)]
        pkg_dirs = {
            _dirname(f.path) for f in py if f.path.rsplit("/", 1)[-1].startswith("__init__.")
        }
        # PEP 420 implicit namespace packages have no __init__.py, so grow the
        # set downward: any directory of Python files whose parent is already a
        # package is one too. Shallowest first, so parents settle before
        # children are tested. Growth only ever starts from an explicit root,
        # which keeps unrelated top-level script directories out.
        for directory in sorted({_dirname(f.path) for f in py}, key=lambda d: d.count("/")):
            if directory and directory not in pkg_dirs and _dirname(directory) in pkg_dirs:
                pkg_dirs.add(directory)
        self._pkg_dirs = pkg_dirs
        for f in sorted(py, key=lambda f: (f.path.count("/"), f.path)):
            name = self._module_name(f.path, pkg_dirs)
            if not name:
                continue
            if name in self.by_module:
                self.ambiguous.add(name)  # two roots claim the same module
            else:
                self.by_module[name] = f.path

    @staticmethod
    def _module_name(path: str, pkg_dirs: set[str]) -> str:
        stem = path.rsplit("/", 1)[-1]
        stem = stem[: stem.rfind(".")]
        parts: list[str] = []
        d = _dirname(path)
        while d and d in pkg_dirs:
            parts.append(d.rsplit("/", 1)[-1])
            d = _dirname(d)
        parts.reverse()
        if stem == "__init__":
            return ".".join(parts)
        return ".".join(parts + [stem])

    def _package_of(self, path: str) -> str:
        name = self._module_name(path, self._pkg_dirs)
        if path.rsplit("/", 1)[-1].startswith("__init__."):
            return name
        return name.rsplit(".", 1)[0] if "." in name else ""

    def resolve(self, src: str, module: str, level: int, names: tuple[str, ...]):
        if level:
            parts = [p for p in self._package_of(src).split(".") if p]
            climb = level - 1
            parts = parts[: len(parts) - climb] if climb <= len(parts) else []
            base = ".".join(parts + ([module] if module else []))
        else:
            base = module
        if not base:
            return [], EXACT

        # `from pkg import submodule` depends on the submodule, not just the
        # package, so named submodules are preferred when they exist.
        submodules = [
            self.by_module[f"{base}.{n}"] for n in names
            if f"{base}.{n}" in self.by_module
        ]
        if submodules:
            return submodules, EXACT
        if base in self.by_module:
            conf = AMBIGUOUS if base in self.ambiguous else EXACT
            return [self.by_module[base]], conf
        return [], EXACT


# -- TypeScript / JavaScript --------------------------------------------------

_JSON_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


def _loose_json(text: str):
    """tsconfig.json is JSON with comments and trailing commas."""
    try:
        return json.loads(_TRAILING_COMMA.sub(r"\1", _JSON_COMMENTS.sub("", text)))
    except Exception:
        return None


class NodeResolver:
    """Relative specifiers, tsconfig `paths`, and workspace package names.

    Node's real algorithm is much larger than this; what is implemented is the
    part that decides whether an edge is internal, which is all the graph needs.
    """

    EXTS = (".ts", ".tsx", ".mts", ".cts", ".d.ts", ".js", ".jsx", ".mjs", ".cjs")
    # TypeScript ESM writes `./x.js` for a file that is actually `./x.ts`.
    REWRITE = {".js": (".ts", ".tsx"), ".mjs": (".mts",), ".cjs": (".cts",),
               ".jsx": (".tsx",)}

    def __init__(self, files: list[FileRow], root: Path):
        self.paths = {f.path for f in files}
        self.aliases: list[tuple[str, str, list[str]]] = []  # (dir, prefix, targets)
        self.workspaces: dict[str, str] = {}
        self._load_tsconfigs(root, files)
        self._load_workspaces(root, files)

    def _load_tsconfigs(self, root: Path, files: list[FileRow]) -> None:
        for f in files:
            if not f.path.rsplit("/", 1)[-1].startswith("tsconfig"):
                continue
            data = _loose_json((root / f.path).read_text(errors="replace")) or {}
            opts = data.get("compilerOptions") or {}
            base_dir = _join(_dirname(f.path), opts.get("baseUrl", "."))
            for pattern, targets in (opts.get("paths") or {}).items():
                if not isinstance(targets, list):
                    continue
                self.aliases.append(
                    (base_dir, pattern, [t for t in targets if isinstance(t, str)])
                )
        # Longest pattern wins, matching TypeScript's own precedence.
        self.aliases.sort(key=lambda a: -len(a[1]))

    def _load_workspaces(self, root: Path, files: list[FileRow]) -> None:
        for f in files:
            if f.path.rsplit("/", 1)[-1] != "package.json":
                continue
            data = _loose_json((root / f.path).read_text(errors="replace")) or {}
            name = data.get("name")
            if isinstance(name, str) and name:
                self.workspaces.setdefault(name, _dirname(f.path))

    def _candidates(self, base: str):
        yield base
        stem, dot = base, base.rfind(".")
        ext = base[dot:] if dot > base.rfind("/") else ""
        if ext in self.REWRITE:
            stem = base[:dot]
            for alt in self.REWRITE[ext]:
                yield stem + alt
        for e in self.EXTS:
            yield base + e
        for e in self.EXTS:
            yield f"{base}/index{e}"

    def _first_existing(self, base: str) -> str | None:
        for cand in self._candidates(base):
            if cand in self.paths:
                return cand
        return None

    def resolve(self, src: str, spec: str, names: tuple[str, ...]):
        spec = spec.split("?", 1)[0].split("#", 1)[0]
        if not spec:
            return [], EXACT

        if spec.startswith("."):
            hit = self._first_existing(_join(_dirname(src), spec))
            return ([hit], EXACT) if hit else ([], EXACT)

        for base_dir, pattern, targets in self.aliases:
            matched = self._match_alias(spec, pattern)
            if matched is None:
                continue
            for target in targets:
                hit = self._first_existing(_join(base_dir, target.replace("*", matched)))
                if hit:
                    return [hit], EXACT
            return [], EXACT

        for pkg, directory in self.workspaces.items():
            if spec == pkg or spec.startswith(pkg + "/"):
                sub = spec[len(pkg) :].lstrip("/")
                hit = self._first_existing(_join(directory, sub or "src/index"))
                if hit:
                    return [hit], HEURISTIC
        return [], EXACT

    @staticmethod
    def _match_alias(spec: str, pattern: str) -> str | None:
        if "*" not in pattern:
            return "" if spec == pattern else None
        head, _, tail = pattern.partition("*")
        if spec.startswith(head) and spec.endswith(tail):
            return spec[len(head) : len(spec) - len(tail) or None]
        return None


# -- Go -----------------------------------------------------------------------


class GoResolver:
    """Go imports name a package (a directory), so one import is an edge to
    every file in that directory."""

    def __init__(self, files: list[FileRow], root: Path):
        self.prefix = ""
        for f in files:
            if f.path == "go.mod" or f.path.endswith("/go.mod"):
                for line in (root / f.path).read_text(errors="replace").splitlines():
                    if line.startswith("module "):
                        self.prefix = line.split(None, 1)[1].strip()
                        break
                break
        self.by_dir: dict[str, list[str]] = {}
        for f in files:
            if f.path.endswith(".go"):
                self.by_dir.setdefault(_dirname(f.path), []).append(f.path)

    def resolve(self, src: str, spec: str, names: tuple[str, ...]):
        if not self.prefix or not spec.startswith(self.prefix):
            return [], EXACT
        rel = spec[len(self.prefix) :].lstrip("/")
        return self.by_dir.get(rel, []), EXACT


# -- Java / Rust (path heuristics) --------------------------------------------


class SuffixResolver:
    """Fallback for languages whose module paths mirror directory structure.

    Marked heuristic because it matches on path shape rather than on the
    language's real module resolution.
    """

    def __init__(self, files: list[FileRow], suffixes: tuple[str, ...], sep: str):
        self.sep = sep
        self.by_suffix: dict[str, list[str]] = {}
        for f in files:
            if f.path.endswith(suffixes):
                stem = f.path[: f.path.rfind(".")]
                for start in range(len(stem.split("/"))):
                    key = "/".join(stem.split("/")[start:])
                    self.by_suffix.setdefault(key, []).append(f.path)

    # `crate::a::b` needs the leading segment dropped; `com.foo.Bar.method`
    # needs the trailing one dropped. Try every contiguous run, longest first.
    MAX_PARTS = 12

    def resolve(self, src: str, spec: str, names: tuple[str, ...]):
        parts = [p for p in spec.split(self.sep) if p and p != "*"][: self.MAX_PARTS]
        runs = [
            parts[start:end]
            for start in range(len(parts))
            for end in range(len(parts), start, -1)
        ]
        for run in sorted(runs, key=len, reverse=True):
            hit = self.by_suffix.get("/".join(run))
            if not hit:
                continue
            return (hit, HEURISTIC) if len(hit) == 1 else (hit[:1], AMBIGUOUS)
        return [], EXACT


# -- driver -------------------------------------------------------------------

LANG_GROUP = {
    "python": "python",
    "typescript": "node", "tsx": "node", "javascript": "node",
    "go": "go", "java": "java", "rust": "rust",
}


def build_resolvers(files: list[FileRow], root: Path) -> dict[str, object]:
    langs = {LANG_GROUP.get(f.lang) for f in files}
    out: dict[str, object] = {}
    if "python" in langs:
        out["python"] = PythonResolver(files)
    if "node" in langs:
        out["node"] = NodeResolver(files, root)
    if "go" in langs:
        out["go"] = GoResolver(files, root)
    if "java" in langs:
        out["java"] = SuffixResolver(files, (".java",), ".")
    if "rust" in langs:
        out["rust"] = SuffixResolver(files, (".rs",), "::")
    return out


def resolve_repo(store, repo_id: int, root: Path) -> ResolutionStats:
    """Rewrite every import edge with its resolved target.

    Import edges are rebuilt wholesale rather than updated in place: an import
    can resolve to several files (a Go package, a `from pkg import a, b` naming
    two submodules), so the row count changes and a per-row UPDATE cannot
    express it.
    """
    files = [FileRow(id=f["id"], path=f["path"], lang=f["lang"] or "")
             for f in store.all_files(repo_id)]
    by_path = {f.path: f.id for f in files}
    path_of = {f.id: f.path for f in files}
    lang_of = {f.id: f.lang for f in files}
    resolvers = build_resolvers(files, Path(root))

    rows = store.conn.execute(
        "SELECT src_file, module, names, level, line, raw FROM edges "
        "WHERE repo_id = ? AND kind = ?",
        (repo_id, RAW),
    ).fetchall()

    stats = ResolutionStats(total=len(rows))
    new_edges: list[tuple] = []
    seen: set[tuple] = set()

    for row in rows:
        src_id = row["src_file"]
        module = row["module"] or ""
        try:
            names = tuple(json.loads(row["names"] or "[]"))
        except Exception:
            names = ()
        group = LANG_GROUP.get(lang_of.get(src_id, ""))
        resolver = resolvers.get(group) if group else None
        src_path = path_of.get(src_id)

        targets: list[str] = []
        confidence = EXACT
        if resolver is not None and src_path is not None:
            if group == "python":
                targets, confidence = resolver.resolve(
                    src_path, module, int(row["level"] or 0), names
                )
            else:
                targets, confidence = resolver.resolve(src_path, module, names)

        if targets:
            for target in targets:
                dst = by_path.get(target)
                if dst is None:
                    continue
                key = (src_id, dst, module)
                if key in seen:
                    continue
                seen.add(key)
                new_edges.append(
                    (repo_id, src_id, dst, None, DERIVED, row["raw"], module,
                     row["names"], row["line"], confidence)
                )
                stats.internal += 1
        else:
            external = _is_external(module, group)
            if external:
                stats.external += 1
            else:
                stats.unresolved += 1
            new_edges.append(
                (repo_id, src_id, None, module or None, DERIVED, row["raw"],
                 module, row["names"], row["line"], EXACT if external else 0.0)
            )

    with store.transaction():
        store.conn.execute(
            "DELETE FROM edges WHERE repo_id = ? AND kind = ?", (repo_id, DERIVED)
        )
        store.conn.executemany(
            "INSERT INTO edges(repo_id, src_file, dst_file, dst_external, kind, "
            "raw, module, names, line, confidence) VALUES (?,?,?,?,?,?,?,?,?,?)",
            new_edges,
        )
    return stats


def _is_asset(spec: str) -> bool:
    """A relative specifier naming a file type the indexer does not carry."""
    name = spec.split("?", 1)[0].split("#", 1)[0].rsplit("/", 1)[-1]
    return "." in name and not is_indexable(name)


def _is_external(module: str, group: str | None) -> bool:
    """Distinguish "a third-party package" from "we failed to resolve this"."""
    if not module:
        return False
    if group in ("node", "python"):
        if module.startswith("."):
            # Relative, so in-repo by construction -- unless it names an asset.
            return _is_asset(module)
        return True
    return True
