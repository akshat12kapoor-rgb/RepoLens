"""Query planning, the graph routes, and the model rerank.

The routes' whole point is being *exactly* right where similarity search is only
approximately right, so these tests check them against ground truth read straight
from the source files, not against the index they were built from.
"""

from __future__ import annotations

import pytest

from repolens.core.analyze.imports import resolve_repo
from repolens.core.retrieve import plan as P
from repolens.core.retrieve import rerank as R
from repolens.core.retrieve import routes
from repolens.core.retrieve.plan import Intent
from repolens.core.retrieve.search import Hit
from repolens.core.synth.answer import ask
from repolens.core.synth.model import EchoModel

# -- classification -----------------------------------------------------------

LABELLED = [
    ("What imports flask.sessions?", Intent.TRACE_DEPENDENCY),
    ("Which files depend on src/app/core.py?", Intent.TRACE_DEPENDENCY),
    ("what does `config.py` import?", Intent.TRACE_DEPENDENCY),
    ("Who uses the Store class?", Intent.TRACE_DEPENDENCY),
    ("What is the blast radius of changing utils.py?", Intent.TRACE_DEPENDENCY),
    ("Which modules are untested?", Intent.COVERAGE),
    ("What is the test coverage of the parser?", Intent.COVERAGE),
    ("Is flask.sessions tested?", Intent.COVERAGE),
    ("What tests cover config.py?", Intent.COVERAGE),
    ("Which test files exercise src/flask/sessions.py directly?", Intent.COVERAGE),
    ("What test modules import the parser?", Intent.COVERAGE),
    ("Are the CLI commands covered by tests?", Intent.COVERAGE),
    ("Which source file under src/flask has the lowest line coverage?", Intent.COVERAGE),
    ("How much of src/flask/sessions.py do the tests cover?", Intent.COVERAGE),
    ("Give me an overview of the architecture", Intent.ARCHITECTURE),
    ("How is the codebase organised?", Intent.ARCHITECTURE),
    ("Explain the indexer module", Intent.EXPLAIN_MODULE),
    ("What does the retrieve package do?", Intent.EXPLAIN_MODULE),
    ("Where are session cookies signed?", Intent.LOCATE),
    ("Which file defines the CLI entry point?", Intent.LOCATE),
    ("How does the request context get pushed?", Intent.GENERAL),
    ("Why is the cache keyed by content hash?", Intent.GENERAL),
]


@pytest.mark.parametrize("question,expected", LABELLED)
def test_classification(question, expected):
    assert P.classify(question) == expected


def test_direction_distinguishes_who_imports_from_what_it_imports():
    assert P.direction("What imports sessions.py?") == "importers"
    assert P.direction("what does sessions.py import?") == "imports"
    assert P.direction("Show me the import graph around sessions.py") == "both"


def test_untested_wins_over_the_word_test_alone():
    """"how is X tested" is an ordinary retrieval question, not a coverage one."""
    assert P.classify("How is the parser tested?") == Intent.GENERAL


# -- target resolution --------------------------------------------------------


@pytest.fixture
def graph_repo(repo, store, index):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/core.py", """
        def run():
            return 1
    """)
    repo.write("pkg/sessions.py", """
        from .core import run

        def sign():
            return run()
    """)
    repo.write("pkg/app.py", """
        from .sessions import (
            sign,
        )
        from .core import run

        def main():
            return sign() + run()
    """)
    repo.write("pkg/cli.py", """
        from pkg.sessions import sign
    """)
    repo.write("pkg/other/utils.py", "X = 1\n")
    repo.write("pkg/utils.py", "Y = 1\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))
    resolve_repo(store, repo_id, repo.root)
    return repo_id


def test_resolve_maps_paths_and_dotted_names(store, graph_repo):
    rid = graph_repo
    assert P.resolve(store, rid, "pkg/sessions.py") == ["pkg/sessions.py"]
    assert P.resolve(store, rid, "sessions.py") == ["pkg/sessions.py"]
    assert P.resolve(store, rid, "pkg.sessions") == ["pkg/sessions.py"]
    assert P.resolve(store, rid, "sessions") == ["pkg/sessions.py"]


def test_an_ambiguous_bare_name_resolves_to_nothing(store, graph_repo):
    """Two utils.py files: guessing would send the question to the wrong graph
    and the answer would still read as authoritative."""
    assert P.resolve(store, graph_repo, "utils") == []


def test_an_unknown_name_resolves_to_nothing(store, graph_repo):
    assert P.resolve(store, graph_repo, "nonexistent") == []


def test_plan_resolves_a_trace_target_from_a_sentence(store, graph_repo):
    plan = P.plan(store, graph_repo, "What imports pkg.sessions?")
    assert plan.intent == Intent.TRACE_DEPENDENCY
    assert plan.targets == ["pkg/sessions.py"]
    assert plan.direction == "importers"


def test_an_unresolvable_trace_falls_back_and_says_so(store, graph_repo):
    plan = P.plan(store, graph_repo, "What imports the frobnicator?")
    assert plan.targets == [] and "no indexed file matched" in plan.note


def test_coverage_without_analysis_says_to_run_it(store, graph_repo):
    """graph_repo is indexed and import-resolved but never `--analyze`d."""
    plan = P.plan(store, graph_repo, "Which modules are untested?")
    assert plan.intent == Intent.COVERAGE and "no coverage data" in plan.note


def test_coverage_with_data_has_no_degradation_note(repo, store, graph_repo):
    from repolens.core.analyze.pipeline import analyze_repo

    analyze_repo(store, graph_repo, repo.root)
    plan = P.plan(store, graph_repo, "Which modules are untested?")
    assert plan.note is None and plan.targets == [] and plan.scope is None


def test_coverage_questions_can_be_scoped_to_a_file_or_a_directory(repo, store, graph_repo):
    from repolens.core.analyze.pipeline import analyze_repo

    analyze_repo(store, graph_repo, repo.root)
    assert P.plan(store, graph_repo, "Is pkg/sessions.py tested?").targets == ["pkg/sessions.py"]
    scoped = P.plan(store, graph_repo, "What is the test coverage of the other package?")
    assert scoped.scope == "pkg/other"


# -- the trace route is exact -------------------------------------------------


def test_trace_importers_match_the_source(repo, store, graph_repo):
    plan = P.plan(store, graph_repo, "What imports pkg/sessions.py?")
    routed = routes.apply(store, graph_repo, plan)

    graph = routed.items[0].text
    assert "imported by 2 file(s)" in graph
    assert "pkg/app.py:1" in graph and "pkg/cli.py:1" in graph
    assert "pkg/core.py" not in graph.split("imports ")[0]


def test_trace_hits_quote_the_exact_source_lines(repo, store, graph_repo):
    """The citation invariant, on lines the route synthesised itself."""
    plan = P.plan(store, graph_repo, "What imports pkg/sessions.py?")
    routed = routes.apply(store, graph_repo, plan)

    checked = 0
    for hit in routed.hits:
        source = (repo.root / hit.path).read_text().split("\n")
        assert hit.text == "\n".join(source[hit.start_line - 1:hit.end_line])
        checked += 1
    assert checked >= 2


def test_a_parenthesised_import_is_quoted_whole(repo, store, graph_repo):
    plan = P.plan(store, graph_repo, "What imports pkg/sessions.py?")
    routed = routes.apply(store, graph_repo, plan)
    app = next(h for h in routed.hits if h.path == "pkg/app.py" and "sessions" in h.text)
    assert app.text == "from .sessions import (\n    sign,\n)"
    assert (app.start_line, app.end_line) == (1, 3)


def test_trace_imports_direction_lists_dependencies(store, graph_repo):
    plan = P.plan(store, graph_repo, "what does pkg/app.py import?")
    graph = routes.apply(store, graph_repo, plan).items[0].text
    assert "imports 2 in-repo file(s)" in graph
    assert "pkg/sessions.py" in graph and "pkg/core.py" in graph
    assert "imported by" not in graph


def test_a_long_importer_list_says_how_many_were_not_shown(repo, store, index, monkeypatch):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/hub.py", "X = 1\n")
    for i in range(6):
        repo.write(f"pkg/m{i}.py", "from .hub import X\n")
    index()
    rid = store.upsert_repo(str(repo.root))
    resolve_repo(store, rid, repo.root)
    monkeypatch.setattr(routes, "MAX_LISTED", 4)

    plan = P.plan(store, rid, "What imports pkg/hub.py?")
    graph = routes.apply(store, rid, plan).items[0].text
    assert "imported by 6 file(s)" in graph
    assert "and 2 more not shown" in graph


# -- ask end to end -----------------------------------------------------------


class Recorder:
    model_id = "recorder"
    context_window = 200_000

    def __init__(self, reply="ok"):
        self.reply, self.prompts = reply, []

    def complete(self, system, user, max_tokens=4096):
        self.prompts.append(user)
        return self.reply


def test_ask_puts_the_graph_in_front_of_the_model(repo, store, graph_repo):
    model = Recorder()
    answer = ask(store, graph_repo, str(repo.root), "What imports pkg/sessions.py?",
                 model=model, plan_mode="rules")
    assert "### dependency graph: pkg/sessions.py" in model.prompts[0]
    assert "pkg/cli.py:1" in model.prompts[0]
    assert answer.plan.startswith("trace_dependency")


def test_plan_off_leaves_ask_unchanged(repo, store, graph_repo):
    model = Recorder()
    answer = ask(store, graph_repo, str(repo.root), "What imports pkg/sessions.py?",
                 model=model, plan_mode="off")
    assert "dependency graph" not in model.prompts[0] and answer.plan == ""


def test_coverage_without_analysis_surfaces_the_note(repo, store, graph_repo):
    answer = ask(store, graph_repo, str(repo.root), "Which modules are untested?",
                 model=EchoModel(), plan_mode="rules")
    assert answer.degraded and "no coverage data" in answer.degraded


def test_architecture_route_includes_every_module_summary(repo, store, graph_repo):
    from repolens.core.analyze.pipeline import analyze_repo

    analyze_repo(store, graph_repo, repo.root)
    model = Recorder()
    ask(store, graph_repo, str(repo.root), "Give me an overview of the architecture",
        model=model, plan_mode="rules")
    assert "### module:" in model.prompts[0]


def test_model_classifier_is_used_only_for_unmatched_questions(repo, store, graph_repo):
    class Classifier(Recorder):
        def complete(self, system, user, max_tokens=4096):
            self.prompts.append(user)
            return "trace_dependency" if "classify" in system.lower() else "ok"

    model = Classifier()
    ask(store, graph_repo, str(repo.root), "Why is pkg/sessions.py shaped like this?",
        model=model, plan_mode="llm")
    assert any("Why is" in p for p in model.prompts[:1]), "classifier ran first"

    model = Classifier()
    ask(store, graph_repo, str(repo.root), "What imports pkg/sessions.py?",
        model=model, plan_mode="llm")
    assert len(model.prompts) == 1, "regex matched, so no classifier call"


def test_classifier_garbage_or_failure_is_general():
    class Bad:
        def complete(self, *a, **k):
            raise RuntimeError("down")

    class Chatty:
        def complete(self, *a, **k):
            return "I think it is about cats"

    assert P.classify_with_model(Bad(), "q") == Intent.GENERAL
    assert P.classify_with_model(Chatty(), "q") == Intent.GENERAL


# -- rerank -------------------------------------------------------------------


def hit(i, score):
    return Hit(chunk_id=i, path=f"f{i}.py", start_line=1, end_line=5, label="",
               qualname=f"fn{i}", n_tokens=10, score=score, text=f"def fn{i}(): pass")


class Grader:
    model_id = "grader"

    def __init__(self, reply):
        self.reply = reply

    def complete(self, system, user, max_tokens=0):
        return self.reply


def test_rerank_promotes_the_graded_best_and_redeals_scores():
    hits = [hit(1, 0.9), hit(2, 0.8), hit(3, 0.7)]
    ranked, report = R.rerank(
        Grader('[{"id":3,"grade":3},{"id":1,"grade":1},{"id":2,"grade":0}]'),
        "q", hits)
    assert [h.chunk_id for h in ranked] == [3, 1, 2]
    # Order is carried by score because the packer sorts on it, and the original
    # score values are reused rather than invented.
    assert [h.score for h in ranked] == [0.9, 0.8, 0.7]
    assert report.moved == 3 and report.graded == 3


def test_rerank_never_adds_or_drops_candidates():
    hits = [hit(i, 1 - i / 10) for i in range(1, 6)]
    ranked, _ = R.rerank(Grader('[{"id":5,"grade":3},{"id":99,"grade":3}]'), "q", hits)
    assert sorted(h.chunk_id for h in ranked) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("reply", ["no json here", "[not json]", '{"id":1}', "[]", ""])
def test_rerank_fails_open_on_a_bad_reply(reply):
    hits = [hit(1, 0.9), hit(2, 0.8)]
    ranked, report = R.rerank(Grader(reply), "q", hits)
    assert ranked == hits and report.error


def test_rerank_fails_open_when_the_call_raises():
    class Down:
        def complete(self, *a, **k):
            raise TimeoutError

    hits = [hit(1, 0.9), hit(2, 0.8)]
    ranked, report = R.rerank(Down(), "q", hits)
    assert ranked == hits and "TimeoutError" in report.error


def test_rerank_tolerates_fenced_json_and_ignores_out_of_range_grades():
    reply = 'Sure:\n```json\n[{"id":2,"grade":3},{"id":1,"grade":9}]\n```'
    ranked, report = R.rerank(Grader(reply), "q", [hit(1, 0.9), hit(2, 0.8)])
    assert [h.chunk_id for h in ranked] == [2, 1] and report.graded == 1


def test_rerank_only_grades_the_top_candidates():
    hits = [hit(i, 1 - i / 100) for i in range(1, 8)]
    ranked, report = R.rerank(Grader('[{"id":2,"grade":3}]'), "q", hits, candidates=3)
    assert report.candidates == 3
    assert [h.chunk_id for h in ranked[3:]] == [4, 5, 6, 7]


def test_rerank_header_is_compact_and_informative():
    h = hit(1, 0.5)
    assert R.header(h) == "f1.py:1-5 · fn1 · def fn1(): pass"


def test_ask_with_rerank_reports_it(repo, store, graph_repo):
    answer = ask(store, graph_repo, str(repo.root), "how does sign work",
                 model=Recorder('[{"id":1,"grade":3}]'), rerank=True)
    assert answer.rerank.startswith("rerank")


def test_a_bare_directory_path_scopes_a_coverage_question(repo, store, graph_repo):
    """"under src/flask" has a slash and no extension, so it is neither a file
    path nor a dotted module; without this the scope was silently dropped and a
    question about one package was answered for the whole repository."""
    from repolens.core.analyze.pipeline import analyze_repo

    analyze_repo(store, graph_repo, repo.root)
    plan = P.plan(store, graph_repo, "Are any source files under pkg/other untested?")
    assert plan.intent == Intent.COVERAGE and plan.scope == "pkg/other"


def test_directory_paths_are_mentions_but_file_paths_are_not_double_counted():
    assert P.mentions("Which files under src/flask are untested?")[0] == "src/flask"
    got = P.mentions("Is src/flask/sessions.py tested?")
    assert got[0] == "src/flask/sessions.py" and "src/flask" not in got


def test_a_directory_shaped_mention_is_not_guessed_to_be_a_file(store, graph_repo):
    """`pkg/other` ends in a name that matches no file stem, but `src/flask` ended
    in `flask`, which matched flask/__init__.py and sent a package question to one
    file. A mention with a slash and no extension is a directory, not a stem."""
    assert P.resolve(store, graph_repo, "pkg/other") == []
    assert P.resolve(store, graph_repo, "sessions") == ["pkg/sessions.py"], "bare names still resolve"


def test_a_directory_named_like_its_package_resolves_as_a_directory(repo, store, index):
    """The Flask shape: `src/flask/__init__.py` exists, and "src/flask" must
    scope a question to the directory rather than resolve to that one file."""
    repo.write("src/flask/__init__.py", "from .app import App\n")
    repo.write("src/flask/app.py", "class App:\n    pass\n")
    index()
    rid = store.upsert_repo(str(repo.root))
    assert P.resolve(store, rid, "src/flask") == []
    assert P.resolve_dir(store, rid, "src/flask") == "src/flask"
