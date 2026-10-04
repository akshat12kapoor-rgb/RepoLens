"""The CI gate: fail the build when quality drops, never when nothing changed.

Three suites feed it:

  retrieval   ranked-file metrics on the pinned fixture      (no model)
  routes      planner + graph/coverage routes, exact sets    (no model)
  answers     model answers *replayed from recorded replies* (no model, no network)

It compares them with a committed baseline and returns one of three outcomes,
deliberately kept apart because they call for different action:

  0  ok          nothing regressed
  1  regression  something that worked no longer does -- fix the code
  2  stale       the gate cannot judge (a recorded reply no longer matches the
                 prompt, the fixture is on the wrong ref, the provider changed) --
                 re-record or re-prepare; do NOT read this as a code failure

A case that passed in the baseline and fails now is a regression even when the
average improves: an average that rises while two cases break is not progress.
Improvements are reported but never gate; raising the bar is an explicit,
reviewed `--update-baseline`, not something a green run does on its own.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

BASELINE = Path("evals/baseline.json")
RULES_FILE = Path("evals/gate.yaml")

OK, REGRESSION, STALE = 0, 1, 2

DEFAULT_RULES = {
    "retrieval": {"mrr_drop": 0.02, "recall_at_10_drop": 0.0},
    "routes": {"pass_rate_drop": 0.0},
    "answers": {"pass_rate_drop": 0.0, "claim_support_drop": 0.05, "unsupported_max": 0},
}


def load_rules(path: Path = RULES_FILE) -> dict:
    rules = {k: dict(v) for k, v in DEFAULT_RULES.items()}
    if Path(path).is_file():
        for suite, overrides in (yaml.safe_load(Path(path).read_text()) or {}).items():
            rules.setdefault(suite, {}).update(overrides or {})
    return rules


@dataclass
class Finding:
    level: str  # regression | stale | improvement | info
    suite: str
    message: str


@dataclass
class Row:
    suite: str
    metric: str
    before: float | None
    after: float | None

    @property
    def delta(self) -> float | None:
        return None if self.before is None or self.after is None else self.after - self.before


@dataclass
class Verdict:
    findings: list[Finding] = field(default_factory=list)
    rows: list[Row] = field(default_factory=list)

    @property
    def code(self) -> int:
        levels = {f.level for f in self.findings}
        if "regression" in levels:
            return REGRESSION
        if "stale" in levels:
            return STALE
        return OK

    def add(self, level: str, suite: str, message: str) -> None:
        self.findings.append(Finding(level, suite, message))


# -- snapshots ----------------------------------------------------------------


def retrieval_snapshot(case_files: list[Path], repo: Path, provider) -> dict:
    from repolens.evals import runner
    from repolens.evals.metrics import aggregate

    scores = []
    for path in case_files:
        result = runner.run(Path(path), Path(repo), tag="gate", modes=("hybrid",),
                            provider=provider)
        scores.extend(s for s in result.cases if s.mode == "hybrid")
    return {
        "aggregate": aggregate(scores),
        "cases": {s.case_id: {"recall_at_10": s.recall_at_10, "mrr": s.mrr} for s in scores},
    }


def routes_snapshot(case_files: list[Path], repo: Path) -> dict:
    from repolens.evals import routes as R

    result = R.run([Path(p) for p in case_files], Path(repo), tag="gate")
    return {"aggregate": result.aggregate,
            "cases": {s.case_id: s.passed for s in result.scores}}


def answers_snapshot(cases_path: Path, repo: Path, model, provider, *, plan_mode: str,
                     budget) -> dict:
    from repolens.evals import answers as A

    result = A.run(Path(cases_path), Path(repo), tag="gate", model=model, provider=provider,
                   plan_mode=plan_mode, budget=budget)
    return {
        "model": model.model_id,
        "aggregate": result.aggregate,
        "cases": {s.case_id: {"passed": s.passed, "error": s.error} for s in result.scores},
    }


# -- comparison ---------------------------------------------------------------


def _drop(before: float, after: float) -> float:
    return before - after


def compare(baseline: dict, current: dict, rules: dict | None = None) -> Verdict:
    rules = rules or load_rules()
    v = Verdict()

    # Comparing across a different fixture or embedding model compares two
    # different experiments, so say so instead of reporting a phantom change.
    for key in ("fixture_ref", "provider"):
        b, c = baseline.get(key), current.get(key)
        if b and c and b != c:
            v.add("stale", "setup", f"{key} changed: baseline {b!r}, now {c!r}; "
                  f"results are not comparable until the baseline is re-recorded")

    if "retrieval" in baseline and "retrieval" in current:
        _retrieval(baseline["retrieval"], current["retrieval"], rules["retrieval"], v)
    if "routes" in baseline and "routes" in current:
        _routes(baseline["routes"], current["routes"], rules["routes"], v)
    if "answers" in baseline:
        if "answers" not in current:
            v.add("stale", "answers", "no recorded replies to replay")
        else:
            _answers(baseline["answers"], current["answers"], rules["answers"], v)
    return v


def _retrieval(base: dict, cur: dict, rule: dict, v: Verdict) -> None:
    for metric, tol in (("mrr", rule["mrr_drop"]), ("recall_at_10", rule["recall_at_10_drop"])):
        b, a = base["aggregate"].get(metric), cur["aggregate"].get(metric)
        v.rows.append(Row("retrieval", metric, b, a))
        if b is not None and a is not None and _drop(b, a) > tol + 1e-9:
            v.add("regression", "retrieval", f"{metric} fell {b:.3f} -> {a:.3f} (tolerance {tol})")
    for case_id, b in base["cases"].items():
        a = cur["cases"].get(case_id)
        if a is None:
            v.add("stale", "retrieval", f"{case_id}: in the baseline but no longer run")
        elif b["recall_at_10"] > 0 and a["recall_at_10"] == 0:
            v.add("regression", "retrieval", f"{case_id}: no longer found in the top 10")
        elif a["mrr"] > b["mrr"] + 1e-9:
            v.add("improvement", "retrieval", f"{case_id}: mrr {b['mrr']:.2f} -> {a['mrr']:.2f}")
        elif b["mrr"] - a["mrr"] > 1e-9:
            v.add("info", "retrieval", f"{case_id}: mrr {b['mrr']:.2f} -> {a['mrr']:.2f}")
    for case_id in cur["cases"].keys() - base["cases"].keys():
        v.add("info", "retrieval", f"{case_id}: new case, not in the baseline")


def _routes(base: dict, cur: dict, rule: dict, v: Verdict) -> None:
    b, a = base["aggregate"].get("pass_rate"), cur["aggregate"].get("pass_rate")
    v.rows.append(Row("routes", "pass_rate", b, a))
    if b is not None and a is not None and _drop(b, a) > rule["pass_rate_drop"] + 1e-9:
        v.add("regression", "routes", f"pass_rate fell {b:.3f} -> {a:.3f}")
    for case_id, passed in base["cases"].items():
        now = cur["cases"].get(case_id)
        if now is None:
            v.add("stale", "routes", f"{case_id}: in the baseline but no longer run")
        elif passed and not now:
            v.add("regression", "routes", f"{case_id}: passed in the baseline, fails now")
        elif now and not passed:
            v.add("improvement", "routes", f"{case_id}: now passes")
    for case_id in cur["cases"].keys() - base["cases"].keys():
        v.add("info", "routes", f"{case_id}: new case, not in the baseline")


def _answers(base: dict, cur: dict, rule: dict, v: Verdict) -> None:
    if base.get("model") != cur.get("model"):
        v.add("stale", "answers", f"replaying {cur.get('model')!r} but the baseline was "
              f"recorded with {base.get('model')!r}")
    stale = []
    for case_id, b in base["cases"].items():
        now = cur["cases"].get(case_id)
        if now is None:
            stale.append(case_id)
        elif now["error"] and "ReplayMiss" in now["error"]:
            stale.append(case_id)
        elif now["error"]:
            v.add("regression", "answers", f"{case_id}: could not run ({now['error'][:80]})")
        elif b["passed"] and not now["passed"]:
            v.add("regression", "answers", f"{case_id}: passed in the baseline, fails now")
        elif now["passed"] and not b["passed"]:
            v.add("improvement", "answers", f"{case_id}: now passes")
    if stale:
        v.add("stale", "answers",
              f"{len(stale)} case(s) have no recorded reply for the current prompt "
              f"({', '.join(stale[:4])}{'…' if len(stale) > 4 else ''}): packing, ranking or "
              f"prompts changed -- re-record with `eval answers`, then --update-baseline")

    for metric in ("pass_rate", "claim_support"):
        b, a = base["aggregate"].get(metric), cur["aggregate"].get(metric)
        v.rows.append(Row("answers", metric, b, a))
    b, a = base["aggregate"].get("pass_rate"), cur["aggregate"].get("pass_rate")
    if not stale and b is not None and a is not None and _drop(b, a) > rule["pass_rate_drop"] + 1e-9:
        v.add("regression", "answers", f"pass_rate fell {b:.3f} -> {a:.3f}")
    b, a = base["aggregate"].get("claim_support"), cur["aggregate"].get("claim_support")
    if b is not None and a is not None and _drop(b, a) > rule["claim_support_drop"] + 1e-9:
        v.add("regression", "answers", f"claim_support fell {b:.3f} -> {a:.3f}")
    unsupported = cur["aggregate"].get("unsupported_total", 0)
    v.rows.append(Row("answers", "unsupported_total",
                      base["aggregate"].get("unsupported_total"), unsupported))
    if unsupported > rule["unsupported_max"]:
        v.add("regression", "answers", f"{unsupported:.0f} unsupported citation(s); "
              f"the limit is {rule['unsupported_max']}")


# -- baseline I/O -------------------------------------------------------------


def write_baseline(snapshot: dict, path: Path = BASELINE) -> Path:
    snapshot = dict(snapshot, created=int(time.time()))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
    return Path(path)


def read_baseline(path: Path = BASELINE) -> dict:
    if not Path(path).is_file():
        raise FileNotFoundError(f"no baseline at {path}; create one with --update-baseline")
    return json.loads(Path(path).read_text())
