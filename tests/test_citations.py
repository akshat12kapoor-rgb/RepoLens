"""Citation validation and the ask pipeline.

These are the tests behind the project's central claim: that every location in
an answer was actually retrieved. The enforcement is code, so it is testable
without a language model -- an adversarial stub that emits deliberately wrong
citations proves the check works, which a well-behaved model never would.
"""

from __future__ import annotations

import pytest

from repolens.core.context.evidence import BODY, SKELETON, EvidenceItem, EvidenceSet
from repolens.core.synth import citations as C
from repolens.core.synth.answer import ask
from repolens.core.synth.model import EchoModel


@pytest.fixture
def evidence():
    return EvidenceSet(items=[
        EvidenceItem(kind=BODY, text="body", n_tokens=10, path="src/app.py",
                     start_line=100, end_line=140),
        EvidenceItem(kind=SKELETON, text="skel", n_tokens=5, path="src/config.py",
                     start_line=1, end_line=80),
    ])


# -- parsing ------------------------------------------------------------------


def test_parses_ranges_and_single_lines():
    found = C.parse("See [a/b.py:10-20] and [c.py:5].")
    assert found == [("[a/b.py:10-20]", "a/b.py", 10, 20),
                     ("[c.py:5]", "c.py", 5, 5)]


def test_prose_containing_colons_is_not_a_citation():
    assert C.parse("Note: this is important [see below] at 10-20.") == []
    assert C.parse("[not a path:10]") == []


# -- validation ---------------------------------------------------------------


def test_a_citation_inside_a_shown_span_is_exact(evidence):
    text, report = C.validate("The handler is at [src/app.py:110-120].", evidence)
    assert report.ok == 1 and report.unsupported == 0
    assert report.precision == 1.0
    assert "[src/app.py:110-120]" in text


def test_wrong_lines_in_a_retrieved_file_are_snapped(evidence):
    """The model found the right file but drifted on arithmetic. Repair rather
    than discard: the location is real and was shown."""
    text, report = C.validate("See [src/app.py:138-260].", evidence)
    assert report.repaired == 1 and report.unsupported == 0
    assert "[src/app.py:100-140]" in text
    assert "138-260" not in text


def test_a_file_that_was_never_retrieved_is_stripped(evidence):
    text, report = C.validate("It lives in [src/secret.py:1-10].", evidence)
    assert report.unsupported == 1 and report.precision == 0.0
    assert "src/secret.py" not in text
    assert C.UNSUPPORTED_MARK in text


def test_a_range_overlapping_nothing_shown_is_stripped(evidence):
    text, report = C.validate("See [src/app.py:900-950].", evidence)
    assert report.unsupported == 1
    assert C.UNSUPPORTED_MARK in text


def test_precision_counts_repairs_as_correct(evidence):
    _, report = C.validate(
        "[src/app.py:110-120] and [src/app.py:138-260] and [gone.py:1-2].",
        evidence,
    )
    assert (report.ok, report.repaired, report.unsupported) == (1, 1, 1)
    assert report.precision == pytest.approx(2 / 3)


def test_an_answer_with_no_citations_has_precision_one(evidence):
    _, report = C.validate("I could not find this in the retrieved code.", evidence)
    assert report.total == 0 and report.precision == 1.0


def test_unsupported_paths_are_reported(evidence):
    _, report = C.validate("[a.py:1-2] and [b.py:3-4] and [src/app.py:105].", evidence)
    assert C.unsupported_paths(report) == ["a.py", "b.py"]


# -- pipeline -----------------------------------------------------------------


@pytest.fixture
def answerable(repo, store, index):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/sessions.py", '''
        import hashlib


        def sign_cookie(value: str, secret: str) -> str:
            """Sign a session cookie with the application secret."""
            return hashlib.sha256((value + secret).encode()).hexdigest()
    ''')
    repo.write("pkg/config.py", "SECRET = 'x'\n")
    index()
    return store, store.upsert_repo(str(repo.root))


def test_ask_returns_only_citations_that_were_retrieved(answerable, repo):
    store, repo_id = answerable
    answer = ask(store, repo_id, str(repo.root), "How is a session cookie signed?",
                 model=EchoModel())
    assert answer.validation.unsupported == 0
    assert answer.validation.precision == 1.0
    for ev in answer.evidence:
        assert ev.path in answer.evidence_set.paths


def test_ask_strips_a_hallucinated_citation(answerable, repo):
    """The adversarial case: a model naming a file that was never retrieved."""

    class Hallucinating:
        model_id = "adversarial"
        context_window = 200_000

        def complete(self, system, user, max_tokens=4096):
            return ("The signing happens in [pkg/sessions.py:1-3] using a key "
                    "loaded from [vendor/crypto/hidden.py:42-99].")

    store, repo_id = answerable
    answer = ask(store, repo_id, str(repo.root), "How is a cookie signed?",
                 model=Hallucinating())
    assert answer.validation.unsupported == 1
    assert "vendor/crypto/hidden.py" not in answer.text
    assert C.UNSUPPORTED_MARK in answer.text
    # Half the citations resolved, which is above the re-ask threshold.
    assert not answer.reasked


def test_a_mostly_unsupported_answer_is_re_asked_once(answerable, repo):
    """Citations that almost all fail to resolve usually mean retrieval missed,
    not that the model misbehaved -- so it gets one retry with more room."""

    class MostlyWrong:
        model_id = "adversarial"
        context_window = 200_000
        calls = 0

        def complete(self, system, user, max_tokens=4096):
            type(self).calls += 1
            return ("Found in [vendor/a.py:1-2], [vendor/b.py:3-4], "
                    "[vendor/c.py:5-6] and [pkg/sessions.py:1-3].")

    store, repo_id = answerable
    answer = ask(store, repo_id, str(repo.root), "How is a cookie signed?",
                 model=MostlyWrong())
    assert answer.validation.precision < 0.3
    assert answer.reasked
    assert MostlyWrong.calls == 2, "exactly one retry, never a loop"


def test_ask_logs_the_query(answerable, repo):
    store, repo_id = answerable
    ask(store, repo_id, str(repo.root), "How is a cookie signed?", model=EchoModel())
    row = store.conn.execute(
        "SELECT question, model, answer FROM query_log ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row["model"] == "echo-v1" and row["question"]


def test_ask_on_an_empty_index_says_so(repo, store, index):
    repo.write("notes.md", "nothing here\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))
    answer = ask(store, repo_id, str(repo.root), "where is the parser?",
                 model=EchoModel())
    assert answer.validation.unsupported == 0
