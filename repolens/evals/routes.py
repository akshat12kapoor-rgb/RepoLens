"""Route evaluation: does the planner send a question to the right place, and is
what the route hands the model *exactly right*?

No model is involved, so this suite is free, instant and deterministic -- which
is why it can gate CI on every push. It checks the part of the system whose
answer is a fact rather than prose: the import graph and the coverage table.

Case shapes (see evals/cases/*routes*.yaml):

    route: trace_dependency            # the intent the planner must choose
    target: src/flask/sessions.py      # the single file it must resolve
    direction: importers | imports
    expect_files: [...]                # the exact set, from `ast`, not the index

    route: coverage
    scope: src/flask                   # optional: the directory it must scope to
    expect_text: ["0 of 20 source files under src/flask/ are untested"]
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from repolens.core.context import evidence as E
from repolens.core.retrieve import plan as P
from repolens.core.retrieve import routes
from repolens.core.store.db import Store

RUNS_DIR = Path("evals/runs")

_PATH_LINE = re.compile(r"^  (\S+?)(?::\d+)?(?: \(imported at [^)]*\))?$")


@dataclass
class RouteScore:
    case_id: str
    passed: bool = False
    failures: list[str] = field(default_factory=list)
    intent: str = ""
    targets: list[str] = field(default_factory=list)
    precision: float | None = None
    recall: float | None = None
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def listed_files(item_text: str, direction: str) -> set[str]:
    """Files listed under the importers or imports heading of a graph item."""
    heading = "imported by" if direction == "importers" else "imports "
    out: set[str] = set()
    active = False
    for line in item_text.splitlines():
        if line and not line.startswith(" "):
            active = line.startswith(heading)
            continue
        if active:
            match = _PATH_LINE.match(line)
            if match and "…" not in line:
                out.add(match.group(1))
    return out


def score_case(case: dict, store: Store, repo_id: int) -> RouteScore:
    want_intent = case.get("route", "trace_dependency")
    plan = P.plan(store, repo_id, case["question"])
    s = RouteScore(case_id=case["id"], intent=plan.intent.value, targets=list(plan.targets))
    fail = s.failures

    if plan.intent.value != want_intent:
        fail.append(f"planned as {plan.intent.value}, expected {want_intent}")
    if "target" in case and plan.targets != [case["target"]]:
        fail.append(f"resolved {plan.targets or 'nothing'}, expected [{case['target']}]")
    if "direction" in case and plan.direction != case["direction"]:
        fail.append(f"direction {plan.direction}, expected {case['direction']}")
    if "scope" in case and plan.scope != case["scope"]:
        fail.append(f"scoped to {plan.scope!r}, expected {case['scope']!r}")

    routed = routes.apply(store, repo_id, plan)
    kinds = (E.GRAPH, E.COVERAGE)
    text = "\n".join(i.text for i in routed.items if i.kind in kinds)
    wants_facts = "expect_files" in case or "expect_text" in case
    if wants_facts and not text:
        fail.append("the route produced no facts for the model")

    if "expect_files" in case:
        got = listed_files(text, case.get("direction", "importers"))
        want = set(case["expect_files"])
        s.missing, s.extra = sorted(want - got), sorted(got - want)
        s.recall = len(got & want) / len(want) if want else 1.0
        s.precision = len(got & want) / len(got) if got else (1.0 if not want else 0.0)
        if s.missing:
            fail.append(f"missing {s.missing}")
        if s.extra:
            fail.append(f"extra {s.extra}")

    for needle in case.get("expect_text", []):
        if needle not in text:
            fail.append(f"route text lacks {needle!r}")

    s.passed = not fail
    return s


def aggregate(scores: list[RouteScore]) -> dict[str, float]:
    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    out = {
        "n_cases": len(scores),
        "pass_rate": sum(s.passed for s in scores) / len(scores) if scores else 0.0,
        "set_precision": mean(s.precision for s in scores),
        "set_recall": mean(s.recall for s in scores),
    }
    return {k: v for k, v in out.items() if v is not None}


@dataclass
class RouteRun:
    tag: str
    scores: list[RouteScore]
    aggregate: dict
    meta: dict

    def to_json(self) -> dict:
        return {"tag": self.tag, "meta": self.meta, "aggregate": self.aggregate,
                "cases": [s.as_dict() for s in self.scores]}


def run(case_files: list[Path], repo: Path, *, tag: str = "routes") -> RouteRun:
    from repolens.evals.runner import check_fixture, load_cases

    store = Store.open(repo)
    repo_id = store.upsert_repo(str(Path(repo).resolve()))
    scores: list[RouteScore] = []
    warnings = []
    for path in case_files:
        fixture, cases = load_cases(path)
        if (w := check_fixture(repo, fixture)):
            warnings.append(w)
        scores.extend(score_case(c, store, repo_id) for c in cases)
    store.close()
    return RouteRun(tag=tag, scores=scores, aggregate=aggregate(scores),
                    meta={"cases_files": [str(p) for p in case_files], "repo": str(repo),
                          "warnings": warnings, "timestamp": int(time.time()), "tag": tag})


def save(result: RouteRun, runs_dir: Path = RUNS_DIR) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{result.meta['timestamp']}-routes-{result.tag}.json"
    path.write_text(json.dumps(result.to_json(), indent=2))
    return path
