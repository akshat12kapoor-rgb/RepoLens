"""Generate eval cases whose ground truth does not come from RepoLens.

Hand-written cases do not scale to dozens, and cases generated *from the index*
would grade the tool against itself. These are derived with Python's own `ast`
module and a deliberately separate, simple import resolver, so a disagreement
with RepoLens is a finding about one of the two -- not a tautology.

Two kinds are produced:

  symbols   "where is `X` defined?"  ->  the file that defines it (unique names only)
  graph     "what imports M?" / "what does M import?"  ->  the exact file set

The resolver is intentionally narrow: it understands `src/<pkg>/` layouts and
the import spellings Python has (absolute, relative, `import a.b`, and
`from pkg import submodule`). Anything it cannot resolve is left out rather than
guessed, because a wrong expectation is worse than a missing case.
"""

from __future__ import annotations

import ast
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".eval-fixtures"}


def python_files(root: Path) -> list[str]:
    out = []
    for path in sorted(Path(root).rglob("*.py")):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        out.append(rel.as_posix())
    return out


def module_map(files: list[str], src_root: str) -> dict[str, str]:
    """dotted module name -> file, for files under `src_root` (e.g. "src")."""
    prefix = src_root.rstrip("/") + "/"
    out: dict[str, str] = {}
    for path in files:
        if not path.startswith(prefix):
            continue
        parts = path[len(prefix):-3].split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if parts:
            out[".".join(parts)] = path
    return out


def _package_of(path: str, src_root: str) -> str | None:
    """Dotted package a file lives in (itself, for an `__init__.py`)."""
    prefix = src_root.rstrip("/") + "/"
    if not path.startswith(prefix):
        return None
    # `pkg/__init__.py` and `pkg/mod.py` both live in package `pkg`: relative
    # imports resolve against the directory, so the file's own name is dropped.
    return ".".join(path[len(prefix):-3].split("/")[:-1]) or None


def imports_of(root: Path, path: str, modules: dict[str, str], src_root: str) -> set[str]:
    """Files inside the repo that `path` imports, by the resolver described above."""
    try:
        tree = ast.parse((Path(root) / path).read_text(), filename=path)
    except (SyntaxError, UnicodeDecodeError, OSError):
        return set()
    package = _package_of(path, src_root)
    found: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in modules:
                    found.add(modules[alias.name])
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if package is None:
                    continue
                base = package.split(".")
                if node.level > 1:
                    base = base[: len(base) - (node.level - 1)]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            subs = [f"{module}.{a.name}" if module else a.name for a in node.names]
            submodules = [s for s in subs if s in modules]
            # `from pkg import a, b` imports submodules a and b when they exist;
            # any name that is not a submodule is an attribute of `pkg` itself.
            # `from . import x` therefore does not "import the package" -- that
            # edge is noise for "what imports X?".
            if module in modules and (len(submodules) < len(subs) or "*" in
                                      [a.name for a in node.names]):
                found.add(modules[module])
            found.update(modules[s] for s in submodules)
    found.discard(path)
    return found


def import_graph(root: Path, src_root: str) -> dict[str, set[str]]:
    files = python_files(root)
    modules = module_map(files, src_root)
    return {f: imports_of(root, f, modules, src_root) for f in files}


def top_level_defs(root: Path, path: str) -> list[tuple[str, str]]:
    """[(kind, name)] for module-level classes and functions."""
    try:
        tree = ast.parse((Path(root) / path).read_text(), filename=path)
    except (SyntaxError, UnicodeDecodeError, OSError):
        return []
    out = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            out.append(("class", node.name))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(("function", node.name))
    return out


def symbol_cases(root: Path, src_root: str, *, limit: int = 14) -> list[dict]:
    """"Where is X defined?" for names defined exactly once in the package.

    A name defined in two files has no single right answer, so it is skipped.
    Public names only; the selection is spread across files (round-robin) so the
    suite is not a dozen cases about one module.
    """
    files = [f for f in python_files(root) if f.startswith(src_root.rstrip("/") + "/")]
    defs: dict[str, list[tuple[str, str]]] = {}
    for path in files:
        for kind, name in top_level_defs(root, path):
            if not name.startswith("_") and len(name) >= 6:
                defs.setdefault(name, []).append((path, kind))
    unique = {n: v[0] for n, v in defs.items() if len(v) == 1}

    queues: dict[str, list[tuple[str, str]]] = {}
    for name, (path, kind) in sorted(unique.items()):
        queues.setdefault(path, []).append((name, kind))

    picked: list[tuple[str, str, str]] = []
    pending = [(path, list(items)) for path, items in sorted(queues.items())]
    while len(picked) < limit and any(items for _, items in pending):
        for path, items in pending:
            if items and len(picked) < limit:
                name, kind = items.pop(0)
                picked.append((name, kind, path))

    return [{
        "id": f"symbol-{name}",
        "question": f"Where is the {'class' if kind == 'class' else 'function'} `{name}` defined?",
        "intent": "locate",
        "must_cite": [path],
    } for name, kind, path in picked]


def graph_cases(root: Path, src_root: str, *, importers: int = 10, imports: int = 8,
                max_listed: int = 30) -> list[dict]:
    """Exact-set import questions, for modules with a manageable, non-trivial answer."""
    graph = import_graph(root, src_root)
    modules = module_map(list(graph), src_root)
    by_path = {v: k for k, v in modules.items()}

    reverse: dict[str, set[str]] = {}
    for src, targets in graph.items():
        for target in targets:
            reverse.setdefault(target, set()).add(src)

    def slug(path: str) -> str:
        return path.replace("/", "-").removesuffix(".py")

    cases = []
    wanted = sorted((p for p in reverse if p in by_path and 2 <= len(reverse[p]) <= max_listed
                     and not p.endswith("__init__.py")),
                    key=lambda p: (-len(reverse[p]), p))
    for path in wanted[:importers]:
        cases.append({
            "id": f"importers-{slug(path)}",
            "question": f"What imports {by_path[path]}?",
            "route": "trace_dependency", "direction": "importers",
            "target": path, "expect_files": sorted(reverse[path]),
        })
    own = sorted((p for p in graph if p in by_path and 2 <= len(graph[p]) <= max_listed
                  and not p.endswith("__init__.py")),
                 key=lambda p: (-len(graph[p]), p))
    for path in own[:imports]:
        cases.append({
            "id": f"imports-{slug(path)}",
            "question": f"What does {path} import from inside the repo?",
            "route": "trace_dependency", "direction": "imports",
            "target": path, "expect_files": sorted(graph[path]),
        })
    return cases


HEADER = """\
# GENERATED by `repolens eval generate` -- do not edit by hand.
# Ground truth comes from Python's `ast` and a separate import resolver
# (repolens/evals/generate.py), not from the RepoLens index, so a disagreement is
# a finding about one of the two rather than the tool agreeing with itself.
"""
