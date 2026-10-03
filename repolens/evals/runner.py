"""Eval runner.

Runs every case in every mode against a pinned fixture repo and writes one JSON
file per run. `compare` diffs two runs case by case, because an average that
improves by 3% while two cases regress is not an improvement anyone wants to
ship blind.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from repolens.core.retrieve.search import search
from repolens.core.store.db import Store
from repolens.evals.metrics import (AnswerScore, CaseScore, aggregate,
                                    aggregate_answers, score_answer, score_case)

RUNS_DIR = Path("evals/runs")


def run_ask(
    cases_path: Path,
    repo: Path,
    *,
    tag: str,
    provider=None,
    model=None,
    budget=None,
) -> tuple[list[AnswerScore], dict, dict]:
    """Score the full answer pipeline, not just retrieval.

    With the deterministic stand-in model, citation precision is near-tautological
    -- it can only cite headings it was handed. What this genuinely exercises is
    the plumbing: packing, rendering, parsing, validation and repair. Real
    precision numbers need a real model.
    """
    from repolens.core.store.db import Store
    from repolens.core.synth.answer import ask

    fixture, cases = load_cases(cases_path)
    warning = check_fixture(repo, fixture)
    store = Store.open(repo)
    repo_id = store.upsert_repo(str(Path(repo).resolve()))

    scores = []
    for case in cases:
        answer = ask(store, repo_id, str(repo), case["question"],
                     provider=provider, model=model, budget=budget)
        scores.append(score_answer(case, answer))
    store.close()
    meta = {
        "cases_file": str(cases_path), "repo": str(repo), "fixture": fixture,
        "model": getattr(model, "model_id", None),
        "provider": getattr(provider, "model_id", None),
        "warning": warning, "timestamp": int(time.time()), "tag": tag,
    }
    return scores, aggregate_answers(scores), meta


@dataclass
class RunResult:
    tag: str
    cases: list[CaseScore]
    by_mode: dict[str, dict[str, float]]
    meta: dict

    def to_json(self) -> dict:
        return {
            "tag": self.tag,
            "meta": self.meta,
            "by_mode": self.by_mode,
            "cases": [c.as_dict() for c in self.cases],
        }


def load_cases(path: Path) -> tuple[dict, list[dict]]:
    doc = yaml.safe_load(path.read_text())
    return doc.get("fixture", {}), doc["cases"]


def check_fixture(repo: Path, fixture: dict) -> str | None:
    """A fixture on the wrong ref invalidates every expectation in the file."""
    want = fixture.get("ref")
    if not want:
        return None
    try:
        got = subprocess.run(
            ["git", "-C", str(repo), "describe", "--tags", "--always"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except Exception:
        return None
    return None if got == want else f"fixture is at {got!r}, cases expect {want!r}"


def run(
    cases_path: Path,
    repo: Path,
    *,
    tag: str,
    modes: tuple[str, ...] = ("lexical", "semantic", "hybrid"),
    provider=None,
    limit: int = 10,
    weights: dict[str, float] | None = None,
) -> RunResult:
    fixture, cases = load_cases(cases_path)
    warning = check_fixture(repo, fixture)

    store = Store.open(repo)
    repo_id = store.upsert_repo(str(Path(repo).resolve()))
    scores: list[CaseScore] = []

    for mode in modes:
        if mode in ("semantic", "hybrid") and provider is None:
            continue
        for case in cases:
            started = time.perf_counter()
            result = search(
                store, repo_id, case["question"], mode=mode, limit=limit,
                provider=provider, weights=weights,
            )
            elapsed = (time.perf_counter() - started) * 1000
            scores.append(score_case(case, result.hits, mode, elapsed))

    by_mode = {
        mode: aggregate([s for s in scores if s.mode == mode])
        for mode in {s.mode for s in scores}
    }
    store.close()
    return RunResult(
        tag=tag,
        cases=scores,
        by_mode=by_mode,
        meta={
            "cases_file": str(cases_path),
            "repo": str(repo),
            "fixture": fixture,
            "provider": getattr(provider, "model_id", None),
            "weights": weights,
            "limit": limit,
            "warning": warning,
            "timestamp": int(time.time()),
        },
    )


def save(result: RunResult, runs_dir: Path = RUNS_DIR) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{result.meta['timestamp']}-{result.tag}.json"
    path.write_text(json.dumps(result.to_json(), indent=2))
    return path


def load_run(ref: str, runs_dir: Path = RUNS_DIR) -> dict:
    """Accept a path, or a tag naming the most recent run with that tag."""
    direct = Path(ref)
    if direct.is_file():
        return json.loads(direct.read_text())
    matches = sorted(runs_dir.glob(f"*-{ref}.json"))
    if not matches:
        raise FileNotFoundError(f"no run found for {ref!r}")
    return json.loads(matches[-1].read_text())


def diff(before: dict, after: dict, mode: str) -> dict:
    """Per-metric deltas plus the individual cases that moved."""
    b_agg = before["by_mode"].get(mode, {})
    a_agg = after["by_mode"].get(mode, {})
    metrics = {
        m: {"before": b_agg.get(m, 0.0), "after": a_agg.get(m, 0.0),
            "delta": a_agg.get(m, 0.0) - b_agg.get(m, 0.0)}
        for m in sorted(set(b_agg) | set(a_agg))
    }
    b_cases = {c["case_id"]: c for c in before["cases"] if c["mode"] == mode}
    a_cases = {c["case_id"]: c for c in after["cases"] if c["mode"] == mode}
    moved = []
    for case_id in sorted(set(b_cases) | set(a_cases)):
        b = b_cases.get(case_id, {}).get("mrr", 0.0)
        a = a_cases.get(case_id, {}).get("mrr", 0.0)
        if abs(a - b) > 1e-9:
            moved.append({"case_id": case_id, "before": b, "after": a, "delta": a - b})
    moved.sort(key=lambda m: m["delta"])
    return {"metrics": metrics, "moved": moved}
