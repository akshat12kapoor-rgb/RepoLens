"""Reproducible eval fixtures.

An eval is only comparable across machines and weeks if the repository under it
is the same repository: the same tag, indexed the same way, with the same
coverage report loaded. `prepare` makes that one command, so a CI job and a
laptop start from identical state instead of "whatever clone was lying around".

A case file declares its fixture:

    fixture:
      repo: flask
      url: https://github.com/pallets/flask.git
      ref: "3.0.3"
      coverage_report: evals/fixtures/flask-3.0.3-coverage.xml   # optional
"""

from __future__ import annotations

import subprocess
from pathlib import Path

DEFAULT_DEST = Path(".eval-fixtures")


class FixtureError(RuntimeError):
    pass


def _git(args: list[str], cwd: Path | None = None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if out.returncode != 0:
        raise FixtureError(f"git {' '.join(args)}: {out.stderr.strip()[:200]}")
    return out.stdout.strip()


def clone(fixture: dict, dest: Path) -> Path:
    """The fixture checkout, cloned shallowly at its pinned ref if absent."""
    for key in ("repo", "url", "ref"):
        if not fixture.get(key):
            raise FixtureError(f"fixture is missing {key!r}; cannot reproduce it")
    path = Path(dest) / fixture["repo"]
    if not (path / ".git").exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _git(["clone", "-q", "--depth", "1", "--branch", str(fixture["ref"]),
              fixture["url"], str(path)])
    got = _git(["describe", "--tags", "--always"], cwd=path)
    if got != str(fixture["ref"]):
        raise FixtureError(
            f"{path} is at {got!r} but the cases expect {fixture['ref']!r}; every "
            f"expectation in the file assumes that exact ref")
    return path


def prepare(fixture: dict, dest: Path = DEFAULT_DEST, *, provider: str = "auto",
            progress=lambda message: None) -> Path:
    """Clone, index, analyze, embed and load the coverage report. Idempotent."""
    from repolens.core.analyze import coverage as CV
    from repolens.core.analyze.naming import HeuristicSummarizer
    from repolens.core.analyze.pipeline import analyze_repo
    from repolens.core.embed.pipeline import embed_repo
    from repolens.core.embed.registry import get_provider
    from repolens.core.indexer.pipeline import Indexer, IndexOptions
    from repolens.core.store.db import Store

    progress("cloning")
    root = clone(fixture, Path(dest)).resolve()
    store = Store.open(root)
    try:
        repo_id = store.upsert_repo(str(root))
        progress("indexing")
        Indexer(root, store, IndexOptions()).run()
        progress("analysing")
        # A heuristic summarizer keeps the module summaries -- which are packed
        # into every prompt -- identical run to run. A model summarizer would
        # make the whole eval depend on a second, unrecorded model.
        analyze_repo(store, repo_id, root, summarizer=HeuristicSummarizer())
        progress("embedding")
        embed_repo(store, repo_id, get_provider(provider))
        report = fixture.get("coverage_report")
        if report:
            progress("loading coverage report")
            CV.ingest(store, repo_id, root, Path(report))
    finally:
        store.close()
    return root
