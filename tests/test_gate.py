"""The CI gate's decisions.

The properties that matter are the ones a naive "is the average still high?"
check gets wrong: a case that breaks while another improves, a stale cache read
as a code failure, and a gate that quietly raises its own bar.
"""

from __future__ import annotations

import pytest

from repolens.evals import gate as G


def retrieval(cases, **agg):
    return {"aggregate": {"mrr": 0.95, "recall_at_10": 1.0, **agg}, "cases": cases}


def snap(**suites):
    return {"fixture_ref": "3.0.3", "provider": "static", **suites}


GOOD_RETRIEVAL = retrieval({"a": {"recall_at_10": 1.0, "mrr": 1.0},
                            "b": {"recall_at_10": 1.0, "mrr": 0.9}})
GOOD_ROUTES = {"aggregate": {"pass_rate": 1.0}, "cases": {"r1": True, "r2": True}}


def answers(cases, *, model="gemini/x", **agg):
    return {"model": model,
            "aggregate": {"pass_rate": 1.0, "claim_support": 1.0, "unsupported_total": 0, **agg},
            "cases": {k: {"passed": v, "error": None} if not isinstance(v, dict) else v
                      for k, v in cases.items()}}


def codes(base, cur, rules=None):
    v = G.compare(base, cur, rules or G.DEFAULT_RULES)
    return v.code, v


# -- ok ------------------------------------------------------------------------


def test_identical_runs_are_ok():
    s = snap(retrieval=GOOD_RETRIEVAL, routes=GOOD_ROUTES, answers=answers({"x": True}))
    code, v = codes(s, s)
    assert code == G.OK and not [f for f in v.findings if f.level in ("regression", "stale")]


def test_an_improvement_never_gates_and_is_reported():
    base = snap(routes={"aggregate": {"pass_rate": 0.5}, "cases": {"r1": True, "r2": False}})
    cur = snap(routes={"aggregate": {"pass_rate": 1.0}, "cases": {"r1": True, "r2": True}})
    code, v = codes(base, cur)
    assert code == G.OK
    assert any(f.level == "improvement" and "r2" in f.message for f in v.findings)


# -- regressions ---------------------------------------------------------------


def test_a_small_mrr_drop_inside_the_tolerance_passes_and_a_larger_one_fails():
    base = snap(retrieval=GOOD_RETRIEVAL)
    within = snap(retrieval=retrieval(GOOD_RETRIEVAL["cases"], mrr=0.94))
    beyond = snap(retrieval=retrieval(GOOD_RETRIEVAL["cases"], mrr=0.90))
    assert codes(base, within)[0] == G.OK
    code, v = codes(base, beyond)
    assert code == G.REGRESSION and any("mrr fell" in f.message for f in v.findings)


def test_a_case_that_stops_being_found_fails_even_when_the_average_holds():
    base = snap(retrieval=retrieval({"a": {"recall_at_10": 1.0, "mrr": 1.0},
                                     "b": {"recall_at_10": 0.0, "mrr": 0.0}}))
    cur = snap(retrieval=retrieval({"a": {"recall_at_10": 0.0, "mrr": 0.0},
                                    "b": {"recall_at_10": 1.0, "mrr": 1.0}}))
    code, v = codes(base, cur)
    assert code == G.REGRESSION and any("a: no longer found" in f.message for f in v.findings)


def test_one_case_breaking_while_another_is_fixed_is_a_regression():
    """Same pass rate, different cases: the average hides it."""
    base = snap(routes={"aggregate": {"pass_rate": 0.5}, "cases": {"r1": True, "r2": False}})
    cur = snap(routes={"aggregate": {"pass_rate": 0.5}, "cases": {"r1": False, "r2": True}})
    code, v = codes(base, cur)
    assert code == G.REGRESSION
    assert any("r1" in f.message and f.level == "regression" for f in v.findings)


def test_an_unsupported_citation_fails_the_gate_outright():
    base = snap(answers=answers({"x": True}))
    cur = snap(answers=answers({"x": True}, unsupported_total=1))
    code, v = codes(base, cur)
    assert code == G.REGRESSION and any("unsupported citation" in f.message for f in v.findings)


def test_claim_support_dropping_past_the_tolerance_fails():
    base = snap(answers=answers({"x": True}))
    assert codes(base, snap(answers=answers({"x": True}, claim_support=0.97)))[0] == G.OK
    assert codes(base, snap(answers=answers({"x": True}, claim_support=0.90)))[0] == G.REGRESSION


def test_an_answer_that_passed_and_now_fails_is_a_regression():
    code, _ = codes(snap(answers=answers({"x": True})),
                    snap(answers=answers({"x": False}, pass_rate=0.0)))
    assert code == G.REGRESSION


# -- stale ---------------------------------------------------------------------


def test_a_replay_miss_is_stale_not_a_code_failure():
    """The prompt changed, so the recorded reply no longer applies. That is a
    reason to re-record, and must not look like the code got worse."""
    base = snap(answers=answers({"x": True, "y": True}))
    cur = snap(answers=answers({"x": True,
                                "y": {"passed": False, "error": "ReplayMiss: no recorded reply"}},
                               pass_rate=0.5))
    code, v = codes(base, cur)
    assert code == G.STALE
    assert not any(f.level == "regression" for f in v.findings), "a miss is not a pass-rate drop"
    assert any("re-record" in f.message for f in v.findings)


def test_a_different_replay_model_is_stale():
    code, _ = codes(snap(answers=answers({"x": True}, model="gemini/a")),
                    snap(answers=answers({"x": True}, model="gemini/b")))
    assert code == G.STALE


def test_a_changed_provider_or_fixture_is_stale():
    base = snap(routes=GOOD_ROUTES)
    assert codes(base, dict(base, provider="hashing"))[0] == G.STALE
    assert codes(base, dict(base, fixture_ref="3.1.0"))[0] == G.STALE


def test_no_recorded_replies_at_all_is_stale():
    assert codes(snap(answers=answers({"x": True})), snap())[0] == G.STALE


def test_a_regression_outranks_staleness():
    base = snap(routes=GOOD_ROUTES, answers=answers({"x": True}))
    cur = snap(routes={"aggregate": {"pass_rate": 0.5}, "cases": {"r1": False, "r2": True}})
    assert codes(base, cur)[0] == G.REGRESSION


def test_a_case_dropped_from_the_suite_is_stale_not_silently_ignored():
    code, v = codes(snap(routes=GOOD_ROUTES),
                    snap(routes={"aggregate": {"pass_rate": 1.0}, "cases": {"r1": True}}))
    assert code == G.STALE and any("r2" in f.message for f in v.findings)


def test_new_cases_are_noted_but_do_not_gate():
    code, v = codes(snap(routes=GOOD_ROUTES),
                    snap(routes={"aggregate": {"pass_rate": 1.0},
                                 "cases": {"r1": True, "r2": True, "r3": False}}))
    assert code == G.OK and any("r3" in f.message and f.level == "info" for f in v.findings)


# -- rules and baseline io -----------------------------------------------------


def test_rules_can_be_tightened_from_a_file(tmp_path):
    f = tmp_path / "gate.yaml"
    f.write_text("retrieval:\n  mrr_drop: 0.0\n")
    rules = G.load_rules(f)
    assert rules["retrieval"]["mrr_drop"] == 0.0
    assert rules["retrieval"]["recall_at_10_drop"] == 0.0, "unmentioned keys keep their defaults"
    base = snap(retrieval=GOOD_RETRIEVAL)
    assert codes(base, snap(retrieval=retrieval(GOOD_RETRIEVAL["cases"], mrr=0.94)), rules)[0] == G.REGRESSION


def test_missing_rules_file_means_defaults(tmp_path):
    assert G.load_rules(tmp_path / "absent.yaml") == G.DEFAULT_RULES


def test_baseline_roundtrips_and_a_missing_one_says_how_to_make_it(tmp_path):
    path = tmp_path / "baseline.json"
    with pytest.raises(FileNotFoundError, match="--update-baseline"):
        G.read_baseline(path)
    G.write_baseline(snap(routes=GOOD_ROUTES), path)
    back = G.read_baseline(path)
    assert back["routes"] == GOOD_ROUTES and back["created"] > 0


def test_the_delta_table_carries_signed_deltas():
    base = snap(retrieval=GOOD_RETRIEVAL)
    v = G.compare(base, snap(retrieval=retrieval(GOOD_RETRIEVAL["cases"], mrr=0.90)))
    row = next(r for r in v.rows if r.metric == "mrr")
    assert row.delta == pytest.approx(-0.05)
