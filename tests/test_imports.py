"""Import resolution.

Resolution decides every edge in the graph, so these cases are drawn from the
layouts that actually broke it: src/ trees, PEP 420 namespace packages, empty
__init__.py files, TypeScript's .js-means-.ts convention, and asset imports.
"""

from __future__ import annotations

import pytest

from repolens.core.analyze.imports import DERIVED, resolve_repo


@pytest.fixture
def resolved(repo, store, index):
    def run():
        index()
        repo_id = store.upsert_repo(str(repo.root))
        stats = resolve_repo(store, repo_id, repo.root)
        return stats, repo_id

    return run


def edges(store, repo_id) -> set[tuple[str, str]]:
    return {
        (r["src"], r["dst"])
        for r in store.conn.execute(
            "SELECT a.path src, b.path dst FROM edges e "
            "JOIN files a ON a.id = e.src_file JOIN files b ON b.id = e.dst_file "
            "WHERE e.repo_id = ? AND e.kind = ?",
            (repo_id, DERIVED),
        )
    }


# -- Python -------------------------------------------------------------------


def test_src_layout_absolute_imports(repo, store, resolved):
    repo.write("src/pkg/__init__.py", "")
    repo.write("src/pkg/core.py", "def go(): pass\n")
    repo.write("src/pkg/api.py", "from pkg.core import go\nimport pkg.core\n")
    _, repo_id = resolved()
    assert ("src/pkg/api.py", "src/pkg/core.py") in edges(store, repo_id)


def test_relative_imports_at_several_depths(repo, store, resolved):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/helpers.py", "X = 1\n")
    repo.write("pkg/sub/__init__.py", "")
    repo.write("pkg/sub/thing.py", "from .. import helpers\nfrom ..helpers import X\n")
    repo.write("pkg/sub/other.py", "from .thing import Y\n")
    _, repo_id = resolved()
    got = edges(store, repo_id)
    assert ("pkg/sub/thing.py", "pkg/helpers.py") in got
    assert ("pkg/sub/other.py", "pkg/sub/thing.py") in got


def test_from_dot_import_prefers_the_submodule(repo, store, resolved):
    """`from . import views` depends on views.py, not just the package."""
    repo.write("app/__init__.py", "")
    repo.write("app/views.py", "def index(): pass\n")
    repo.write("app/urls.py", "from . import views\n")
    _, repo_id = resolved()
    assert ("app/urls.py", "app/views.py") in edges(store, repo_id)


def test_empty_init_still_declares_a_package(repo, store, resolved):
    """Regression: zero-byte files were skipped by the walker, so a package
    with an empty __init__.py became invisible and nothing under it resolved."""
    (repo.root / "app").mkdir(parents=True, exist_ok=True)
    (repo.root / "app" / "__init__.py").write_text("")
    repo.write("app/views.py", "def index(): pass\n")
    repo.write("app/urls.py", "from . import views\n")
    stats, repo_id = resolved()
    assert (repo.root / "app" / "__init__.py").stat().st_size == 0
    assert ("app/urls.py", "app/views.py") in edges(store, repo_id)
    assert stats.unresolved == 0


def test_namespace_package_without_init(repo, store, resolved):
    """PEP 420: Flask ships src/flask/sansio/ with no __init__.py."""
    repo.write("src/pkg/__init__.py", "")
    repo.write("src/pkg/typing.py", "Alias = int\n")
    repo.write("src/pkg/sansio/app.py", "from .. import typing as t\n")
    _, repo_id = resolved()
    assert ("src/pkg/sansio/app.py", "src/pkg/typing.py") in edges(store, repo_id)


def test_third_party_imports_are_external_not_unresolved(repo, store, resolved):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/a.py", "import requests\nfrom werkzeug.routing import Map\n")
    stats, repo_id = resolved()
    assert stats.external == 2 and stats.unresolved == 0


# -- TypeScript / JavaScript --------------------------------------------------


def test_relative_specifiers_walk_the_extension_ladder(repo, store, resolved):
    repo.write("src/util.ts", "export const a = 1;\n")
    repo.write("src/nested/index.ts", "export const b = 2;\n")
    repo.write("src/app.ts", 'import {a} from "./util";\nimport {b} from "./nested";\n')
    _, repo_id = resolved()
    got = edges(store, repo_id)
    assert ("src/app.ts", "src/util.ts") in got
    assert ("src/app.ts", "src/nested/index.ts") in got


def test_js_specifier_resolves_to_a_ts_file(repo, store, resolved):
    """TypeScript ESM writes `./x.js` for a source file that is `./x.ts`."""
    repo.write("src/util.ts", "export const a = 1;\n")
    repo.write("src/app.ts", 'import {a} from "./util.js";\n')
    _, repo_id = resolved()
    assert ("src/app.ts", "src/util.ts") in edges(store, repo_id)


def test_tsconfig_path_aliases(repo, store, resolved):
    repo.write("tsconfig.json", """
        {
          // comments and trailing commas are legal here
          "compilerOptions": {
            "baseUrl": ".",
            "paths": { "~utils/*": ["src/shared/*"], },
          },
        }
    """)
    repo.write("src/shared/fmt.ts", "export const f = 1;\n")
    repo.write("src/app.ts", 'import {f} from "~utils/fmt";\n')
    _, repo_id = resolved()
    assert ("src/app.ts", "src/shared/fmt.ts") in edges(store, repo_id)


def test_asset_imports_are_external_not_a_resolution_failure(repo, store, resolved):
    """`import logo from './logo.svg'` points at a file the indexer skips."""
    repo.write("src/app.tsx", 'import logo from "./logo.svg";\n')
    stats, _ = resolved()
    assert stats.unresolved == 0 and stats.external == 1


def test_bare_specifiers_are_external(repo, store, resolved):
    repo.write("src/app.ts", 'import React from "react";\nimport path from "node:path";\n')
    stats, _ = resolved()
    assert stats.external == 2 and stats.unresolved == 0


# -- Go -----------------------------------------------------------------------


def test_go_import_is_an_edge_to_every_file_in_the_package(repo, store, resolved):
    repo.write("go.mod", "module github.com/acme/svc\n\ngo 1.22\n")
    repo.write("store/db.go", "package store\n\nfunc Open() {}\n")
    repo.write("store/tx.go", "package store\n\nfunc Begin() {}\n")
    repo.write("main.go", 'package main\n\nimport "github.com/acme/svc/store"\n')
    _, repo_id = resolved()
    got = edges(store, repo_id)
    assert ("main.go", "store/db.go") in got
    assert ("main.go", "store/tx.go") in got


# -- driver -------------------------------------------------------------------


def test_resolution_is_idempotent(repo, store, resolved):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/a.py", "import requests\n")
    repo.write("pkg/b.py", "from .a import thing\n")
    stats, repo_id = resolved()
    again = resolve_repo(store, repo_id, repo.root)
    assert (again.total, again.internal, again.external, again.unresolved) == (
        stats.total, stats.internal, stats.external, stats.unresolved
    )
    assert edges(store, repo_id)


def test_raw_import_rows_survive_resolution(repo, store, resolved):
    """The parser's record is the input to resolution and must not be consumed
    by it, or a second run would have nothing to work from."""
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/a.py", "import os\n")
    _, repo_id = resolved()
    raw = store.conn.execute(
        "SELECT COUNT(*) FROM edges WHERE repo_id = ? AND kind = 'import'", (repo_id,)
    ).fetchone()[0]
    assert raw > 0
