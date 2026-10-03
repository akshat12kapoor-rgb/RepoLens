"""Extension -> language dispatch.

Files with no grammar still get indexed: they fall through to
`GenericLanguage`, which yields no symbols and leaves the chunker to window
them. That keeps READMEs, configs and unsupported languages searchable
lexically instead of invisible.
"""

from __future__ import annotations

from functools import lru_cache

from repolens.langs.base import GenericLanguage, TreeSitterLanguage
from repolens.langs.go import GoLanguage
from repolens.langs.java import JavaLanguage
from repolens.langs.javascript import JavaScriptLanguage, TsxLanguage, TypeScriptLanguage
from repolens.langs.python import PythonLanguage
from repolens.langs.rust import RustLanguage

_LANGUAGES: list[TreeSitterLanguage] = [
    PythonLanguage(), TypeScriptLanguage(), TsxLanguage(), JavaScriptLanguage(),
    GoLanguage(), RustLanguage(), JavaLanguage(),
]

_BY_EXT: dict[str, TreeSitterLanguage] = {
    ext: lang for lang in _LANGUAGES for ext in lang.extensions
}

# Indexed for text search, but not parsed: no grammar registered yet.
_TEXT_EXT: dict[str, str] = {
    ".md": "markdown", ".mdx": "markdown", ".rst": "rst", ".txt": "text",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".json": "json",
    ".ini": "ini", ".cfg": "ini", ".sh": "shell", ".bash": "shell",
    ".sql": "sql", ".graphql": "graphql", ".proto": "proto",
    ".html": "html", ".css": "css", ".scss": "css",
    ".rb": "ruby", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp",
    ".hpp": "cpp", ".cs": "csharp", ".kt": "kotlin", ".swift": "swift",
    ".php": "php", ".scala": "scala", ".ex": "elixir", ".exs": "elixir",
}

INDEXABLE_EXTENSIONS = frozenset(_BY_EXT) | frozenset(_TEXT_EXT)

# Extensionless or oddly-named files worth indexing. Build manifests are here
# because import resolution reads them: go.mod carries the module prefix that
# decides whether a Go import is internal, and without it the whole Go
# dependency graph comes back empty.
INDEXABLE_NAMES = frozenset({
    "Dockerfile", "Makefile", "README", "LICENSE", "Procfile", "Justfile",
    "go.mod", "go.work", "Gemfile", "CMakeLists.txt", "Pipfile",
})


@lru_cache(maxsize=None)
def _generic(name: str) -> GenericLanguage:
    return GenericLanguage(name)


def for_path(path: str):
    """Return the language handler for a repo-relative path."""
    name = path.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    ext = name[dot:].lower() if dot > 0 else ""
    if ext in _BY_EXT:
        return _BY_EXT[ext]
    if ext in _TEXT_EXT:
        return _generic(_TEXT_EXT[ext])
    if name in INDEXABLE_NAMES:
        return _generic(name.lower())
    return None


CODE_LANGS = frozenset(lang.name for lang in _LANGUAGES)


def is_code(lang: str | None) -> bool:
    """True for languages with a real parser.

    Module inference works on code only: a directory of .rst files is not an
    architectural module, and letting docs and config form modules buries the
    ones that matter.
    """
    return bool(lang) and lang in CODE_LANGS


def is_indexable(path: str) -> bool:
    return for_path(path) is not None
