"""Test coverage: static links, report ingestion, and risk ranking.

The failure these guard against is a confident wrong answer to "what is
untested?". Counting only direct imports calls the most central file untested
(tests import the package, not the module), and ranking by percentage alone
buries a tiny untested helper in front of an untested core.
"""

from __future__ import annotations

import json

import pytest

from repolens.core.analyze import coverage as CV
from repolens.core.analyze.pipeline import analyze_repo


@pytest.fixture
def project(repo, store, index):
    """A package with a re-exporting __init__, tested and untested modules."""
    repo.write("pkg/__init__.py", """
        from .core import Engine
        from .util import helper
    """)
    repo.write("pkg/core.py", """
        from .store import Store

        class Engine:
            def run(self):
                return Store()
    """)
    repo.write("pkg/store.py", """
        class Store:
            def get(self):
                return 1
    """)
    repo.write("pkg/util.py", "def helper():\n    return 1\n")
    repo.write("pkg/orphan.py", "def lonely():\n    return 2\n")
    repo.write("pkg/hub.py", "def central():\n    return 3\n")
    repo.write("pkg/a.py", "from .hub import central\n\ndef a(): return central()\n")
    repo.write("pkg/b.py", "from .hub import central\n\ndef b(): return central()\n")
    repo.write("pkg/c.py", "from .hub import central\n\ndef c(): return central()\n")
    repo.write("tests/test_engine.py", """
        from pkg import Engine

        def test_engine():
            Engine().run()
    """)
    repo.write("tests/test_store.py", """
        from pkg.store import Store

        def test_store():
            Store().get()
    """)
    index()
    rid = store.upsert_repo(str(repo.root))
    result = analyze_repo(store, rid, repo.root)
    return rid, result


def linked_tests(store, rid, path):
    row = store.conn.execute(
        "SELECT c.static_testers FROM coverage c JOIN files f ON f.id = c.file_id "
        "WHERE f.repo_id = ? AND f.path = ?", (rid, path)).fetchone()
    return json.loads(row[0]) if row else None


# -- static -------------------------------------------------------------------


def test_a_direct_import_links_the_test(store, project):
    assert "tests/test_store.py" in linked_tests(store, project[0], "pkg/store.py")


def test_a_name_imported_through_init_reaches_the_defining_module(store, project):
    """`from pkg import Engine` lands on __init__.py; core.py defines it."""
    assert "tests/test_engine.py" in linked_tests(store, project[0], "pkg/core.py")


def test_only_the_names_a_test_imports_are_followed(store, project):
    """test_engine imports Engine, not helper: util.py must not be credited."""
    assert linked_tests(store, project[0], "pkg/util.py") == []


def test_a_file_nothing_tests_has_no_linked_tests(store, project):
    assert linked_tests(store, project[0], "pkg/orphan.py") == []


def test_a_bare_import_is_resolved_by_the_attributes_used(repo, store, index):
    repo.write("lib/__init__.py", "from .engine import Engine\nfrom .other import Other\n")
    repo.write("lib/engine.py", "class Engine:\n    pass\n")
    repo.write("lib/other.py", "class Other:\n    pass\n")
    repo.write("tests/test_x.py", "import lib\n\ndef test_x():\n    lib.Engine()\n")
    index()
    rid = store.upsert_repo(str(repo.root))
    analyze_repo(store, rid, repo.root)
    assert linked_tests(store, rid, "lib/engine.py") == ["tests/test_x.py"]
    assert linked_tests(store, rid, "lib/other.py") == [], "Other is never used"


def test_empty_init_files_and_tests_are_not_candidates(store, project):
    rid = project[0]
    assert linked_tests(store, rid, "tests/test_engine.py") is None
    rows = {r["path"] for r in CV.code_files(store.conn, rid)}
    assert "pkg/orphan.py" in rows and "tests/test_engine.py" not in rows


def test_static_stats_count_what_they_say(project):
    stats = project[1].coverage
    assert stats.source_files == stats.tested + stats.untested
    assert stats.untested >= 1 and stats.test_files == 2


def test_recomputing_static_keeps_dynamic_data(repo, store, project):
    rid = project[0]
    xml = repo.write("coverage.xml", COBERTURA, dedent=False)
    CV.ingest(store, rid, repo.root, xml)
    CV.compute_static(store, rid)
    risk = {r.path: r for r in CV.risk_report(store, rid, limit=None)}
    assert risk["pkg/core.py"].line_rate == pytest.approx(0.5)


# -- dynamic ------------------------------------------------------------------

COBERTURA = """<?xml version="1.0" ?>
<coverage>
  <sources><source>{root}</source></sources>
  <packages><package name="pkg"><classes>
    <class filename="pkg/core.py"><lines>
      <line number="1" hits="1"/><line number="2" hits="1"/>
      <line number="3" hits="0"/><line number="4" hits="0"/>
    </lines></class>
    <class filename="pkg/hub.py"><lines>
      <line number="1" hits="0"/><line number="2" hits="0"/>
    </lines></class>
    <class filename="elsewhere/ghost.py"><lines><line number="1" hits="1"/></lines></class>
  </classes></package></packages>
</coverage>
"""

LCOV = """TN:
SF:pkg/core.py
DA:1,3
DA:2,0
DA:3,1
end_of_record
SF:pkg/hub.py
DA:1,0
end_of_record
"""


def test_cobertura_line_rates_and_ranges_are_ingested(repo, store, project):
    rid = project[0]
    xml = repo.write("coverage.xml", COBERTURA.replace("{root}", str(repo.root)), dedent=False)
    stats = CV.ingest(store, rid, repo.root, xml)
    assert stats.fmt == "cobertura" and stats.matched == 2
    assert stats.unmatched == ["elsewhere/ghost.py"]

    row = store.conn.execute(
        "SELECT c.line_rate, c.covered_lines, c.source FROM coverage c JOIN files f "
        "ON f.id = c.file_id WHERE f.path = 'pkg/core.py'").fetchone()
    assert row["line_rate"] == 0.5 and row["source"] == "cobertura"
    assert json.loads(row["covered_lines"]) == [[1, 2]]


def test_lcov_is_parsed_and_detected(repo, store, project):
    rid = project[0]
    report = repo.write("lcov.info", LCOV, dedent=False)
    assert CV.detect_format(report) == "lcov"
    stats = CV.ingest(store, rid, repo.root, report)
    assert stats.matched == 2
    risk = {r.path: r for r in CV.risk_report(store, rid, limit=None)}
    assert risk["pkg/core.py"].line_rate == pytest.approx(2 / 3)
    assert risk["pkg/hub.py"].line_rate == 0.0


def test_a_new_report_replaces_the_old_one_rather_than_merging(repo, store, project):
    rid = project[0]
    CV.ingest(store, rid, repo.root, repo.write("coverage.xml", COBERTURA, dedent=False))
    CV.ingest(store, rid, repo.root, repo.write("lcov.info", "SF:pkg/hub.py\nDA:1,1\nend_of_record\n", dedent=False))
    risk = {r.path: r for r in CV.risk_report(store, rid, limit=None)}
    assert risk["pkg/hub.py"].line_rate == 1.0
    assert risk["pkg/core.py"].line_rate is None, "stale rate from the first report"


def test_an_ambiguous_suffix_is_skipped_not_guessed(repo, store, index):
    repo.write("a/utils.py", "def f(): pass\n")
    repo.write("b/utils.py", "def g(): pass\n")
    index()
    rid = store.upsert_repo(str(repo.root))
    analyze_repo(store, rid, repo.root)
    report = repo.write("lcov.info", "SF:utils.py\nDA:1,1\nend_of_record\n", dedent=False)
    stats = CV.ingest(store, rid, repo.root, report)
    assert stats.matched == 0 and stats.unmatched == ["utils.py"]


def test_garbage_is_rejected_with_a_clear_error(repo):
    junk = repo.write("report.txt", "hello\n", dedent=False)
    with pytest.raises(ValueError, match="not a Cobertura XML or lcov"):
        CV.detect_format(junk)


def test_analysis_picks_up_a_report_lying_around(repo, store, project):
    rid = project[0]
    repo.write("coverage.xml", COBERTURA.replace("{root}", str(repo.root)), dedent=False)
    result = analyze_repo(store, rid, repo.root)
    assert result.dynamic is not None and result.dynamic.matched == 2


def test_a_malformed_report_does_not_fail_the_analysis(repo, store, project):
    rid = project[0]
    repo.write("coverage.xml", "<coverage><oops", dedent=False)
    result = analyze_repo(store, rid, repo.root)
    assert result.dynamic is None and result.coverage is not None


# -- risk ranking -------------------------------------------------------------


def test_central_untested_files_outrank_peripheral_untested_ones(store, project):
    ranked = CV.risk_report(store, project[0], limit=None)
    untested = [r.path for r in ranked if not r.testers]
    assert untested.index("pkg/hub.py") < untested.index("pkg/orphan.py"), \
        "hub is imported by three files; orphan by none"


def test_files_with_a_test_link_carry_no_static_risk(store, project):
    risk = {r.path: r for r in CV.risk_report(store, project[0], limit=None)}
    assert risk["pkg/store.py"].risk == 0.0
    assert risk["pkg/hub.py"].risk > 0.0


def test_a_well_covered_hub_does_not_outrank_an_untested_file(repo, store, project):
    """The misleading merged list: a 99%-covered file with big centrality has a
    larger centrality x gap than a wholly untested peripheral file."""
    rid = project[0]
    report = repo.write("lcov.info", "SF:pkg/hub.py\n" + "".join(f"DA:{i},1\n" for i in range(1, 100))
                        + "DA:100,0\nend_of_record\n", dedent=False)
    CV.ingest(store, rid, repo.root, report)
    untested, partial = CV.split(CV.risk_report(store, rid, limit=None))
    assert "pkg/hub.py" not in [r.path for r in untested]
    assert "pkg/hub.py" in [r.path for r in partial]
    assert untested, "orphan.py and friends are still untested"
    text = routed(store, rid, "Which modules are untested?")[1].items[0].text
    assert text.index("Untested files") < text.index("pkg/orphan.py") < text.index("Partially covered")


def test_a_line_gap_ranks_by_how_much_is_uncovered(repo, store, project):
    rid = project[0]
    CV.ingest(store, rid, repo.root, repo.write("coverage.xml", COBERTURA, dedent=False))
    risk = {r.path: r for r in CV.risk_report(store, rid, limit=None)}
    # core.py is half covered; the same centrality at 0% would be twice the risk.
    assert risk["pkg/core.py"].risk == pytest.approx(risk["pkg/core.py"].pagerank * 0.5)


def test_prefix_scopes_the_ranking(store, project):
    rows = CV.risk_report(store, project[0], prefix="pkg/", limit=None)
    assert rows and all(r.path.startswith("pkg/") for r in rows)
    assert CV.risk_report(store, project[0], prefix="nothing/", limit=None) == []


def test_status_names_the_signal_a_row_rests_on(store, project):
    risk = {r.path: r for r in CV.risk_report(store, project[0], limit=None)}
    assert "no test imports it" in risk["pkg/orphan.py"].status
    assert "test file(s)" in risk["pkg/store.py"].status


def test_has_data_reflects_whether_analysis_ran(repo, store, index):
    repo.write("x.py", "def f(): pass\n")
    index()
    rid = store.upsert_repo(str(repo.root))
    assert not CV.has_data(store, rid)
    analyze_repo(store, rid, repo.root)
    assert CV.has_data(store, rid) and not CV.has_dynamic(store, rid)


# -- the coverage route -------------------------------------------------------


class Recorder:
    model_id, context_window = "recorder", 200_000

    def __init__(self):
        self.prompts = []

    def complete(self, system, user, max_tokens=4096):
        self.prompts.append(user)
        return "ok"


def routed(store, rid, question):
    from repolens.core.retrieve import plan as P
    from repolens.core.retrieve import routes

    plan = P.plan(store, rid, question)
    return plan, routes.apply(store, rid, plan)


def test_repo_wide_route_counts_match_the_index(store, project):
    rid = project[0]
    _, result = routed(store, rid, "Which modules are untested?")
    text = result.items[0].text
    rows = CV.risk_report(store, rid, limit=None)
    untested = [r for r in rows if not r.testers]
    assert f"{len(untested)} of {len(rows)} source files" in text
    assert "pkg/hub.py" in text and "pkg/orphan.py" in text
    assert text.index("pkg/hub.py") < text.index("pkg/orphan.py"), "ranked by centrality"


def test_a_static_only_answer_says_what_static_means(store, project):
    text = routed(store, project[0], "Which modules are untested?")[1].items[0].text
    assert "STATIC" in text and "not how much of it runs" in text


def test_a_report_changes_the_wording_and_the_numbers(repo, store, project):
    rid = project[0]
    CV.ingest(store, rid, repo.root, repo.write("coverage.xml", COBERTURA, dedent=False))
    text = routed(store, rid, "Which modules are untested?")[1].items[0].text
    assert "STATIC" not in text and "Line rates come from a coverage report" in text
    assert "0% of lines" in text


def test_a_file_question_names_its_tests_and_quotes_the_import(repo, store, project):
    """core.py is tested through `from pkg import Engine`, a re-export."""
    rid = project[0]
    plan, result = routed(store, rid, "Is pkg/core.py tested?")
    assert plan.targets == ["pkg/core.py"]
    assert "tested by tests/test_engine.py" in result.items[0].text

    quoted = [h for h in result.hits if h.path == "tests/test_engine.py"]
    assert quoted and quoted[0].text == "from pkg import Engine"
    source = (repo.root / "tests/test_engine.py").read_text().split("\n")
    assert quoted[0].text == source[quoted[0].start_line - 1]


def test_an_untested_file_is_reported_as_such(store, project):
    text = routed(store, project[0], "Is pkg/orphan.py tested?")[1].items[0].text
    assert "no test imports it" in text and "tested by" not in text


def test_a_scoped_question_only_counts_that_directory(store, project):
    rid = project[0]
    plan, result = routed(store, rid, "What is the test coverage of the tests package?")
    # `tests/` holds only test files, which are not coverage candidates.
    assert plan.scope == "tests"
    assert "0 of 0 source files under tests/" in result.items[0].text


def test_the_model_is_shown_the_coverage_facts(repo, store, project):
    from repolens.core.synth.answer import ask

    model = Recorder()
    ask(store, project[0], str(repo.root), "Which modules are untested?",
        model=model, plan_mode="rules")
    assert "### test coverage: repository" in model.prompts[0]
    assert "pkg/hub.py" in model.prompts[0]


def test_agreement_compares_linked_and_unlinked_files(repo, store, project):
    rid = project[0]
    assert CV.agreement(store, rid) is None, "needs measured data to compare against"
    # store.py has a test link; hub.py does not.
    report = repo.write("lcov.info", "SF:pkg/store.py\nDA:1,1\nDA:2,1\nend_of_record\n"
                                    "SF:pkg/hub.py\nDA:1,0\nDA:2,1\nend_of_record\n", dedent=False)
    CV.ingest(store, rid, repo.root, report)
    a = CV.agreement(store, rid)
    assert (a.linked_n, a.linked_mean, a.unlinked_n, a.unlinked_mean) == (1, 1.0, 1, 0.5)


def test_test_files_in_a_report_are_not_reported_as_unmatched(repo, store, project):
    rid = project[0]
    report = repo.write("lcov.info", "SF:tests/test_engine.py\nDA:1,1\nend_of_record\n"
                                    "SF:vendor/other.py\nDA:1,1\nend_of_record\n", dedent=False)
    stats = CV.ingest(store, rid, repo.root, report)
    assert stats.unmatched == ["vendor/other.py"]


# -- inheritance --------------------------------------------------------------


@pytest.fixture
def inherited(repo, store, index):
    """Mirrors Flask: the tested class subclasses one defined elsewhere."""
    repo.write("lib/__init__.py", "from .app import App\n")
    repo.write("lib/app.py", """
        from .base import Base as SansioBase

        class App(SansioBase):
            def run(self):
                return 1
    """)
    repo.write("lib/base.py", """
        from .root import Root

        class Base(Root):
            def setup(self):
                return 2
    """)
    repo.write("lib/root.py", "class Root:\n    def go(self):\n        return 3\n")
    repo.write("lib/unrelated.py", "class Other:\n    pass\n")
    repo.write("tests/test_app.py", "from lib import App\n\ndef test_app():\n    App().run()\n")
    index()
    rid = store.upsert_repo(str(repo.root))
    analyze_repo(store, rid, repo.root)
    return rid


def test_base_classes_are_credited_even_when_renamed_on_import(store, inherited):
    """`Base as SansioBase` -- the index keeps only `Base`; the alias is in raw."""
    assert linked_tests(store, inherited, "lib/base.py") == ["tests/test_app.py"]


def test_inheritance_is_followed_through_several_levels(store, inherited):
    assert linked_tests(store, inherited, "lib/root.py") == ["tests/test_app.py"]


def test_a_file_not_in_the_inheritance_chain_stays_untested(store, inherited):
    assert linked_tests(store, inherited, "lib/unrelated.py") == []


@pytest.mark.parametrize("signature,bases", [
    ("class A(B):", ["B"]),
    ("class A(B, C):", ["B", "C"]),
    ("class A(mod.B, metaclass=M):", ["B"]),
    ("class A(Generic[T], B[int, str]):", ["Generic", "B"]),
    ("class A:", []),
    ("class A(object):", []),
])
def test_base_names_are_extracted_from_a_signature(signature, bases):
    assert CV._base_names(signature) == bases


def test_every_name_from_a_module_counts_not_just_the_first_statement(repo, store, index):
    """The derived edge table collapses statements from one module into one row
    carrying only the first's names; coverage must see them all."""
    repo.write("lib/__init__.py", "from .a import A\nfrom .b import B\n")
    repo.write("lib/a.py", "class A:\n    pass\n")
    repo.write("lib/b.py", "class B:\n    pass\n")
    repo.write("tests/test_x.py", "from lib import A\nfrom lib import B\n\ndef test_x():\n    A(); B()\n")
    index()
    rid = store.upsert_repo(str(repo.root))
    analyze_repo(store, rid, repo.root)
    assert linked_tests(store, rid, "lib/a.py") == ["tests/test_x.py"]
    assert linked_tests(store, rid, "lib/b.py") == ["tests/test_x.py"], "second statement"


def test_the_static_caveat_says_untested_does_not_mean_never_runs(store, project):
    """Registration/dispatch runs code with no import edge; the model must be told
    so it does not paraphrase 'no test imports it' as 'nothing exercises it'."""
    text = routed(store, project[0], "Which modules are untested?")[1].items[0].text
    assert "no DIRECT test, not that it never runs" in text
    assert "registration or dispatch" in text


def test_the_least_covered_file_is_listed_separately_from_the_most_central_gap(repo, store, project):
    """Centrality x gap ranks a big hub at 92% above a peripheral file at 20%;
    "which file is least covered?" needs the lowest rates in their own list."""
    rid = project[0]
    report = repo.write(
        "lcov.info",
        "SF:pkg/hub.py\n" + "".join(f"DA:{i},1\n" for i in range(1, 12)) + "DA:12,0\nend_of_record\n"
        "SF:pkg/store.py\nDA:1,1\nDA:2,0\nDA:3,0\nDA:4,0\nDA:5,0\nend_of_record\n", dedent=False)
    CV.ingest(store, rid, repo.root, report)
    text = routed(store, rid, "Which modules are untested?")[1].items[0].text
    least = text[text.index("Least covered"):]
    assert least.index("pkg/store.py") < least.index("pkg/hub.py"), "20% before 92%"
