"""Dependency graph metrics and module inference."""

from __future__ import annotations

import pytest

from repolens.core.analyze import graph as G
from repolens.core.analyze import modules as M
from repolens.core.analyze.imports import resolve_repo
from repolens.core.analyze.naming import HeuristicSummarizer, collect_context
from repolens.core.analyze.pipeline import analyze_repo


@pytest.fixture
def analyzed(repo, store, index):
    def run():
        index()
        repo_id = store.upsert_repo(str(repo.root))
        resolve_repo(store, repo_id, repo.root)
        g = G.build(store, repo_id)
        return g, G.compute(g), repo_id

    return run


def paths(store, repo_id):
    return {int(r["id"]): r["path"] for r in store.all_files(repo_id)}


# -- graph --------------------------------------------------------------------


def test_pagerank_favours_the_widely_imported_file(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/core.py", "VALUE = 1\n")
    for name in ("a", "b", "c", "d"):
        repo.write(f"pkg/{name}.py", "from .core import VALUE\n")
    g, metrics, repo_id = analyzed()
    by_path = paths(store, repo_id)
    ranked = sorted(metrics.pagerank.items(), key=lambda kv: -kv[1])
    assert by_path[ranked[0][0]] == "pkg/core.py"
    core = next(f for f, p in by_path.items() if p == "pkg/core.py")
    assert metrics.fan_in[core] == 4 and metrics.fan_out[core] == 0


def test_import_cycles_are_detected(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/a.py", "from .b import B\nA = 1\n")
    repo.write("pkg/b.py", "from .c import C\nB = 1\n")
    repo.write("pkg/c.py", "from .a import A\nC = 1\n")
    repo.write("pkg/loner.py", "X = 1\n")
    g, metrics, repo_id = analyzed()
    by_path = paths(store, repo_id)
    assert len(metrics.cycles) == 1
    assert {by_path[f] for f in metrics.cycles[0]} == {"pkg/a.py", "pkg/b.py", "pkg/c.py"}


def test_acyclic_repo_reports_no_cycles(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/base.py", "X = 1\n")
    repo.write("pkg/top.py", "from .base import X\n")
    _, metrics, _ = analyzed()
    assert metrics.cycles == []


def test_pagerank_is_a_distribution(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/a.py", "from .b import B\n")
    repo.write("pkg/b.py", "B = 1\n")
    _, metrics, _ = analyzed()
    assert sum(metrics.pagerank.values()) == pytest.approx(1.0, abs=1e-6)


def test_metrics_are_persisted(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/a.py", "from .b import B\n")
    repo.write("pkg/b.py", "B = 1\n")
    _, metrics, repo_id = analyzed()
    G.persist(store, metrics)
    rows = store.conn.execute("SELECT COUNT(*) FROM file_metrics").fetchone()[0]
    assert rows == len(metrics.pagerank)


# -- modules ------------------------------------------------------------------


def test_modules_follow_the_directory_tree(repo, store, analyzed):
    repo.write("src/app/__init__.py", "")
    for n in ("views", "urls", "models"):
        repo.write(f"src/app/{n}.py", "from ..lib.util import helper\n")
    repo.write("src/lib/__init__.py", "")
    for n in ("util", "text", "time"):
        repo.write(f"src/lib/{n}.py", "def helper(): pass\n")
    g, metrics, repo_id = analyzed()
    inferred = M.infer(store, repo_id, g, metrics)
    names = {m.name for m in inferred.modules}
    assert names == {"app", "lib"}, names


def test_thin_directories_fold_into_their_parent(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/main.py", "X = 1\n")
    for i in range(6):  # one file each: not modules in their own right
        repo.write(f"pkg/corner{i}/__init__.py", "")
        repo.write(f"pkg/corner{i}/thing.py", "Y = 1\n")
    g, metrics, repo_id = analyzed()
    inferred = M.infer(store, repo_id, g, metrics)
    assert len(inferred.modules) <= 3


def test_roles_come_from_instability(repo, store, analyzed):
    repo.write("lib/__init__.py", "")
    for n in ("a", "b", "c"):
        repo.write(f"lib/{n}.py", "def f(): pass\n")
    repo.write("cli/__init__.py", "")
    for n in ("x", "y", "z"):
        repo.write(f"cli/{n}.py", "from lib.a import f\nfrom lib.b import f as g\n")
    g, metrics, repo_id = analyzed()
    by_name = {m.name: m for m in M.infer(store, repo_id, g, metrics).modules}
    assert by_name["lib"].role == "util"
    assert by_name["cli"].role == "entrypoint"


def test_tests_attach_to_what_they_exercise(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/core.py", "def go(): pass\n")
    repo.write("tests/test_core.py", "from pkg.core import go\n\ndef test_go(): go()\n")
    g, metrics, repo_id = analyzed()
    inferred = M.infer(store, repo_id, g, metrics)
    by_path = paths(store, repo_id)
    owner = {
        by_path[f]: m.name for m in inferred.modules for f in m.members
    }
    assert owner["tests/test_core.py"] == owner["pkg/core.py"]


def test_documentation_does_not_become_a_module(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/core.py", "def go(): pass\n")
    for i in range(8):
        repo.write(f"docs/page{i}.md", f"# Page {i}\n\nProse.\n")
    g, metrics, repo_id = analyzed()
    inferred = M.infer(store, repo_id, g, metrics)
    assert not any("docs" in m.name for m in inferred.modules)


def test_module_naming_drops_packaging_directories():
    assert M.module_name("src/flask/json") == "flask.json"
    assert M.module_name("packages/vite/src/node") == "vite.node"
    assert M.module_name("") == "root"
    # ...but not when nothing would be left: a directory named `lib` is `lib`.
    assert M.module_name("lib") == "lib"
    assert M.module_name("src") == "src"


def test_directory_grouping_folds_until_the_map_is_readable():
    path_of = {i: f"pkg/corner{i}/file.py" for i in range(10)}
    path_of[99] = "pkg/main.py"
    groups = M._group_by_directory(list(path_of), path_of, target=3)
    assert len(groups) <= 3
    assert sum(len(v) for v in groups.values()) == len(path_of)


# -- summaries and the pipeline ----------------------------------------------


def test_heuristic_summary_states_only_indexed_facts(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/core.py", '''
        def go():
            """Run the thing."""
    ''')
    g, metrics, repo_id = analyzed()
    module = M.infer(store, repo_id, g, metrics).modules[0]
    text = HeuristicSummarizer().summarize(
        collect_context(store, module, paths(store, repo_id))
    )
    assert "core.py" in text and "instability" in text


def test_analysis_is_idempotent_and_caches_summaries(repo, store, index):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/core.py", "def go(): pass\n")
    repo.write("pkg/api.py", "from .core import go\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))

    first = analyze_repo(store, repo_id, repo.root)
    second = analyze_repo(store, repo_id, repo.root)
    assert first.summarized > 0 and second.summarized == 0
    assert second.reused == first.summarized
    assert len(second.inference.modules) == len(first.inference.modules)


def test_editing_a_module_invalidates_only_its_summary(repo, store, index):
    repo.write("a/__init__.py", "")
    repo.write("a/one.py", "X = 1\n")
    repo.write("a/two.py", "Y = 2\n")
    repo.write("b/__init__.py", "")
    repo.write("b/three.py", "from a.one import X\n")
    repo.write("b/four.py", "Z = 4\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))
    first = analyze_repo(store, repo_id, repo.root)

    repo.write("a/one.py", "X = 99\n")
    repo.touch_future("a/one.py", 3600)
    index()
    second = analyze_repo(store, repo_id, repo.root)
    assert second.summarized == 1, "only the changed module should re-summarise"
    assert second.reused == first.summarized - 1


# -- the summary cache key covers every input of the summary ---------------------


def _module(store, repo_id, g, metrics):
    return M.infer(store, repo_id, g, metrics).modules[0]


def test_the_summary_key_changes_when_the_member_ranking_changes(repo, store, analyzed):
    """Same files, same contents, different centrality order: the summary names
    the most central files, so a content-only key served a stale one."""
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/hub.py", "def hub(): pass\n")
    repo.write("pkg/a.py", "from .hub import hub\n\ndef a(): return hub()\n")
    repo.write("pkg/b.py", "from .hub import hub\n\ndef b(): return hub()\n")
    g, metrics, rid = analyzed()
    module = _module(store, rid, g, metrics)
    assert len(set(module.centrality.values())) > 1, "the fixture needs a real ranking"
    before = M.members_sha(store, module)

    module.centrality = {f: -c for f, c in module.centrality.items()}  # reverse the ranking
    assert M.members_sha(store, module) != before


def test_the_summary_key_changes_with_the_graph_numbers_it_quotes(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/a.py", "def a(): pass\n")
    g, metrics, rid = analyzed()
    module = _module(store, rid, g, metrics)
    base = M.members_sha(store, module)
    module.fan_in += 1
    assert M.members_sha(store, module) != base


def test_different_summarizers_never_share_a_cache_entry(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/a.py", "def a(): pass\n")
    g, metrics, rid = analyzed()
    module = _module(store, rid, g, metrics)
    assert M.members_sha(store, module, "Heuristic") != M.members_sha(store, module, "Anthropic")
    assert M.members_sha(store, module, "Heuristic") == M.members_sha(store, module, "Heuristic")


def test_an_unchanged_module_keeps_its_key(repo, store, analyzed):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/a.py", "def a(): pass\n")
    g, metrics, rid = analyzed()
    first = M.members_sha(store, _module(store, rid, g, metrics))
    assert first == M.members_sha(store, _module(store, rid, g, metrics))
