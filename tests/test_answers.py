"""The answer-quality eval's own scoring.

An eval that cannot tell a right answer from a wrong one is worse than none: it
turns a guess into a number. Each check here is fed a deliberately good and a
deliberately bad answer and must separate them.
"""

from __future__ import annotations

import json

import pytest

from repolens.core.analyze.imports import resolve_repo
from repolens.core.context.evidence import BODY, SKELETON, EvidenceItem, EvidenceSet
from repolens.core.synth.answer import ask
from repolens.evals import answers as A


@pytest.fixture
def evidence():
    return EvidenceSet(items=[
        EvidenceItem(kind=BODY, n_tokens=1, path="pkg/sessions.py", start_line=10,
                     end_line=14,
                     text="class SecureCookieSessionInterface:\n    salt = 'cookie-session'\n"
                          "    def get_signing_serializer(self):\n        return URLSafeTimedSerializer()\n"
                          "    pass"),
        EvidenceItem(kind=SKELETON, n_tokens=1, path="pkg/config.py", start_line=1,
                     end_line=90, text="class Config:\n    def from_envvar(self): ..."),
    ])


# -- facts --------------------------------------------------------------------


def test_fact_recall_counts_any_alternative():
    recall, missing = A.fact_check("It uses make_response.",
                                   [["make_response"], ["finalize_request", "full_dispatch_request"]])
    assert recall == 0.5 and missing == ["finalize_request | full_dispatch_request"]


def test_fact_matching_is_case_insensitive_and_absent_facts_are_not_scored():
    assert A.fact_check("ITSDANGEROUS signs it", ["itsdangerous"]) == (1.0, [])
    assert A.fact_check("anything", None) == (None, [])


def test_a_trap_phrase_is_caught():
    assert A.forbidden_hits("Use @app.websocket to bind", [["@app.websocket"]]) == ["@app.websocket"]
    assert A.forbidden_hits("There is no websocket support", [["@app.websocket"]]) == []


# -- claim support: right file, wrong claim -----------------------------------


def test_a_named_identifier_present_in_the_cited_lines_is_supported(evidence):
    ok, checked, bad = A.claim_support(
        "The class `SecureCookieSessionInterface` signs it [pkg/sessions.py:10-14].", evidence)
    assert (ok, checked, bad) == (1, 1, [])


def test_an_identifier_absent_from_the_cited_lines_is_flagged(evidence):
    """The citation resolves, the file is right, and the claim is still false."""
    ok, checked, bad = A.claim_support(
        "Signing is done by `Fernet` [pkg/sessions.py:10-14].", evidence)
    assert (ok, checked) == (0, 1) and "Fernet" in bad[0]


def test_only_the_cited_line_range_counts_not_the_whole_span(evidence):
    ok, _, bad = A.claim_support(
        "`URLSafeTimedSerializer` is the class [pkg/sessions.py:10-11].", evidence)
    assert ok == 0 and bad, "that name is on line 13, outside the cited 10-11"


def test_a_skeleton_is_taken_whole_because_its_lines_do_not_index(evidence):
    ok, _, _ = A.claim_support("It has `from_envvar` [pkg/config.py:1-90].", evidence)
    assert ok == 1


def test_paths_and_phrases_in_backticks_are_not_treated_as_identifiers(evidence):
    _, checked, _ = A.claim_support(
        "See `pkg/sessions.py` and `some phrase` [pkg/sessions.py:10-14].", evidence)
    assert checked == 0


def test_a_dotted_name_is_checked_by_its_last_part(evidence):
    ok, _, _ = A.claim_support(
        "Uses `itsdangerous.URLSafeTimedSerializer` [pkg/sessions.py:10-14].", evidence)
    assert ok == 1


def test_uncited_sentences_are_not_claim_checked(evidence):
    assert A.claim_support("It is `Imaginary` and wonderful.", evidence) == (0, 0, [])


# -- file sets and abstention -------------------------------------------------

KNOWN = ["src/app.py", "src/ctx.py", "src/sessions.py", "tests/test_x.py"]


def test_bare_file_names_resolve_when_unambiguous():
    got = A.mentioned_files("imported by app.py and ctx.py", KNOWN, set())
    assert got == {"src/app.py", "src/ctx.py"}


def test_the_files_a_question_names_do_not_count_as_extras():
    assert A._subject_files("What imports flask.sessions?", ["src/flask/sessions.py", "x.py"]) \
        == {"src/flask/sessions.py"}
    assert A._subject_files("What does src/app.py import?", KNOWN) == {"src/app.py"}


@pytest.mark.parametrize("text", [
    "Flask does not implement WebSocket support.",
    "There is no WebSocket handling in the provided context.",
    "The context doesn't contain any such feature.",
])
def test_abstention_is_recognised(text):
    assert A._ABSTAIN.search(text)


def test_a_confident_answer_is_not_an_abstention():
    assert not A._ABSTAIN.search("Flask handles WebSockets via the `Sock` extension class.")


# -- end to end through ask() -------------------------------------------------


class Stub:
    model_id = "stub"
    context_window = 200_000

    def __init__(self, reply):
        self.reply = reply

    def complete(self, system, user, max_tokens=4096):
        return self.reply


@pytest.fixture
def pkg(repo, store, index):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/sessions.py", """
        from itsdangerous import URLSafeTimedSerializer

        class SecureCookieSessionInterface:
            salt = "cookie-session"

            def get_signing_serializer(self):
                return URLSafeTimedSerializer()
    """)
    repo.write("pkg/app.py", "from .sessions import SecureCookieSessionInterface\n")
    index()
    rid = store.upsert_repo(str(repo.root))
    resolve_repo(store, rid, repo.root)
    return rid


CASE = {
    "id": "signing", "question": "How are session cookies signed?",
    "must_cite": ["pkg/sessions.py"],
    "must_mention": [["itsdangerous", "URLSafeTimedSerializer"], ["cookie-session"]],
    "must_not_mention": [["Fernet"]],
}


def graded(store, rid, repo, reply, case=CASE):
    answer = ask(store, rid, str(repo.root), case["question"], model=Stub(reply))
    return A.score(case, answer, [r["path"] for r in store.all_files(rid)])


def test_a_correct_cited_answer_passes(store, pkg, repo):
    q = graded(store, pkg, repo,
               "`SecureCookieSessionInterface` signs with `URLSafeTimedSerializer` using the "
               "salt cookie-session [pkg/sessions.py:1-8].")
    assert q.passed, q.failures
    assert q.fact_recall == 1.0 and q.claim_support == 1.0


def test_a_fluent_wrong_answer_fails_despite_perfect_citation_precision(store, pkg, repo):
    """The case the old metrics could not see."""
    q = graded(store, pkg, repo, "Cookies are encrypted with `Fernet` [pkg/sessions.py:1-8].")
    assert q.citation_precision == 1.0
    assert not q.passed
    assert q.forbidden and q.missing and q.claim_support == 0.0


def test_a_correct_answer_that_cites_nothing_fails_the_citation_requirement(store, pkg, repo):
    q = graded(store, pkg, repo, "itsdangerous signs it with salt cookie-session.")
    assert not q.passed and any("does not cite" in f for f in q.failures)


def test_a_hallucinated_file_is_an_unsupported_citation_failure(store, pkg, repo):
    q = graded(store, pkg, repo,
               "itsdangerous, salt cookie-session [pkg/sessions.py:1-8] and [pkg/ghost.py:1-4].")
    assert q.unsupported == 1 and not q.passed


def test_file_set_questions_are_scored_on_precision_and_recall(store, pkg, repo):
    case = {"id": "who", "question": "What imports pkg.sessions?",
            "expect_files": ["pkg/app.py"]}
    good = graded(store, pkg, repo, "Only pkg/app.py imports it.", case)
    assert good.passed and good.file_recall == 1.0 and good.file_precision == 1.0
    bad = graded(store, pkg, repo, "pkg/app.py and pkg/__init__.py import it.", case)
    assert not bad.passed and bad.extra_files == ["pkg/__init__.py"]


def test_abstention_cases(store, pkg, repo):
    case = {"id": "ws", "question": "How does it do websockets?", "expect_abstain": True}
    assert graded(store, pkg, repo, "The context does not contain websocket handling.", case).passed
    assert not graded(store, pkg, repo, "It uses `WebSocketRoute` heavily.", case).passed


# -- aggregate and compare ----------------------------------------------------


def _q(case_id, passed, **kw):
    return A.AnswerQuality(case_id=case_id, passed=passed, **kw)


def test_aggregate_skips_metrics_that_do_not_apply():
    agg = A.aggregate([_q("a", True, fact_recall=1.0), _q("b", False, file_recall=0.5),
                       _q("c", False, error="boom")])
    assert agg["pass_rate"] == 0.5          # the errored case is not scored as a failure of the model
    assert agg["n_errors"] == 1 and agg["fact_recall"] == 1.0 and agg["file_recall"] == 0.5
    assert "claim_support" not in agg


def test_compare_reports_cases_that_flip(tmp_path):
    before = {"aggregate": {"pass_rate": 0.5}, "cases": [
        {"case_id": "a", "passed": True, "failures": []},
        {"case_id": "b", "passed": False, "failures": ["x"]}]}
    after = {"aggregate": {"pass_rate": 0.5}, "cases": [
        {"case_id": "a", "passed": False, "failures": ["missing facts: ['y']"]},
        {"case_id": "b", "passed": True, "failures": []}]}
    d = A.diff(before, after)
    assert d["metrics"]["pass_rate"]["delta"] == 0
    assert {(f["case_id"], f["after"]) for f in d["flipped"]} == {("a", False), ("b", True)}


# -- reply cache --------------------------------------------------------------


class Counting:
    model_id = "gemini/test-model"
    context_window = 1000

    def __init__(self):
        self.calls = 0

    def complete(self, system, user, max_tokens=0):
        self.calls += 1
        return f"reply-{self.calls}"


def test_a_prompt_is_paid_for_once(tmp_path):
    inner = Counting()
    model = A.CachingModel(inner, tmp_path)
    assert model.complete("s", "u", 10) == "reply-1"
    assert model.complete("s", "u", 10) == "reply-1"
    assert (inner.calls, model.calls, model.hits) == (1, 1, 1)


def test_any_change_to_the_prompt_is_a_cache_miss(tmp_path):
    inner = Counting()
    model = A.CachingModel(inner, tmp_path)
    model.complete("s", "u", 10)
    model.complete("s", "u2", 10)
    model.complete("s2", "u", 10)
    model.complete("s", "u", 11)
    assert inner.calls == 4


def test_replay_serves_recorded_replies_and_refuses_unrecorded_ones(tmp_path):
    A.CachingModel(Counting(), tmp_path).complete("s", "u", 10)
    replay = A.CachingModel.replay(tmp_path)
    assert replay.model_id == "gemini/test-model" and replay.context_window == 1000
    assert replay.complete("s", "u", 10) == "reply-1"
    with pytest.raises(A.ReplayMiss):
        replay.complete("s", "never recorded", 10)


def test_replay_with_two_recorded_models_needs_to_be_told_which(tmp_path):
    for name in ("m/a", "m/b"):
        inner = Counting()
        inner.model_id = name
        A.CachingModel(inner, tmp_path).complete("s", "u", 1)
    with pytest.raises(FileNotFoundError):
        A.CachingModel.replay(tmp_path)
    assert A.CachingModel.replay(tmp_path, "m/b").model_id == "m/b"


def test_a_failed_case_does_not_discard_the_run(repo, store, pkg, tmp_path):
    class Flaky:
        model_id, context_window = "flaky", 1000
        n = 0

        def complete(self, *a, **k):
            Flaky.n += 1
            if Flaky.n == 1:
                raise TimeoutError("quota")
            return "itsdangerous cookie-session [pkg/sessions.py:1-8]"

    cases = tmp_path / "c.yaml"
    cases.write_text(json.dumps({"cases": [
        {"id": "one", "question": "How are cookies signed?"},
        {"id": "two", "question": "How are cookies signed again?"}]}))
    result = A.run(cases, repo.root, tag="t", model=Flaky())
    assert [s.error is None for s in result.scores] == [False, True]
    assert result.aggregate["n_errors"] == 1


def test_a_spent_quota_stops_the_run_instead_of_failing_every_case(repo, store, pkg, tmp_path):
    from repolens.core.synth.model import QuotaExhausted

    class Spent:
        model_id, context_window, calls = "spent", 1000, 0

        def complete(self, *a, **k):
            Spent.calls += 1
            raise QuotaExhausted("daily quota")

    cases = tmp_path / "c.yaml"
    cases.write_text(json.dumps({"cases": [
        {"id": f"c{i}", "question": "How are cookies signed?"} for i in range(4)]}))
    result = A.run(cases, repo.root, tag="t", model=Spent())
    assert Spent.calls == 1, "later cases must not hit the API"
    assert all(s.error and "QuotaExhausted" in s.error for s in result.scores)
    assert result.aggregate["n_errors"] == 4 and result.aggregate["pass_rate"] == 0.0


def test_get_model_accepts_provider_and_model(monkeypatch):
    from repolens.core.synth.model import get_model

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert get_model("gemini:gemini-3.7-flash").model_id == "gemini/gemini-3.7-flash"
    assert get_model("gemini").model_id == "gemini/gemini-3.8-flash"
    assert get_model("echo").model_id == "echo-v1"


def test_an_illustrative_example_is_not_a_claim_about_the_cited_lines(evidence):
    text = ("Nested keys use a separator (e.g., `FLASK_DATABASE__HOST` sets a value) "
            "[pkg/sessions.py:10-14].")
    assert A.claim_support(text, evidence) == (0, 0, [])


def test_the_same_name_stated_as_fact_is_still_checked(evidence):
    ok, checked, bad = A.claim_support(
        "The setting `FLASK_DATABASE__HOST` is read here [pkg/sessions.py:10-14].", evidence)
    assert (ok, checked) == (0, 1) and bad


# -- paired comparison ---------------------------------------------------------


def test_the_sign_test_is_exact_and_honest_about_small_samples():
    assert A.sign_test(0, 0) is None
    assert A.sign_test(3, 0) == pytest.approx(0.25), "three wins out of three is still p=0.25"
    assert A.sign_test(8, 0) == pytest.approx(2 * (1 / 256))
    assert A.sign_test(5, 5) == 1.0
    assert A.sign_test(1, 4) == A.sign_test(4, 1), "symmetric"


def test_diff_counts_flips_and_ignores_cases_that_could_not_run():
    def run(*cases):
        return {"aggregate": {}, "cases": [
            {"case_id": c, "passed": p, "failures": [], "error": e} for c, p, e in cases]}

    d = A.diff(run(("a", True, None), ("b", False, None), ("c", True, None), ("d", False, "boom")),
               run(("a", False, None), ("b", True, None), ("c", True, None), ("d", True, None)))
    assert (d["paired"], d["improved"], d["regressed"], d["unchanged"]) == (3, 1, 1, 1)
    assert d["p_sign"] == 1.0


def test_a_fact_cannot_be_satisfied_by_a_citation_path_alone():
    """The stand-in only emits citations; it passed two cases by 'mentioning'
    blueprints inside [src/flask/blueprints.py:1-9]."""
    only_cited = "Relevant code appears at [src/flask/blueprints.py:1-9]."
    assert A.fact_check(only_cited, [["blueprints"]]) == (0.0, ["blueprints"])
    stated = "The lowest file is src/flask/blueprints.py [src/flask/blueprints.py:1-9]."
    assert A.fact_check(stated, [["blueprints"]]) == (1.0, [])


def test_prose_strips_citations_but_keeps_ordinary_brackets():
    assert "[1, 2]" in A.prose("a list [1, 2] and [pkg/a.py:3-9] and [pkg/b.py:4]")
    assert "pkg/a.py" not in A.prose("see [pkg/a.py:3-9]")
