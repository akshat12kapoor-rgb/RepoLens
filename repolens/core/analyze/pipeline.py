"""One analysis pass: resolve imports, build the graph, infer modules.

Everything downstream of the index is derived and recomputed wholesale. Only
the summaries are cached, because they are the one expensive step.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from repolens.core.analyze import coverage as CV
from repolens.core.analyze import graph as G
from repolens.core.analyze import modules as M
from repolens.core.analyze.imports import ResolutionStats, resolve_repo
from repolens.core.analyze.naming import HeuristicSummarizer, collect_context

Progress = Callable[[str], None]


@dataclass
class AnalysisResult:
    resolution: ResolutionStats
    metrics: G.GraphMetrics
    inference: M.Inference
    coverage: CV.StaticStats | None = None
    dynamic: CV.DynamicStats | None = None
    summarized: int = 0
    reused: int = 0
    elapsed_s: float = 0.0
    paths: dict[int, str] = field(default_factory=dict)

    def line(self) -> str:
        return (
            f"{len(self.inference.modules)} modules · "
            f"{len(self.inference.cross_cutting)} cross-cutting clusters · "
            f"{len(self.metrics.cycles)} import cycles · "
            + (f"{self.coverage.line()} · " if self.coverage else "")
            + f"{self.summarized} summarised ({self.reused} cached) · "
            f"{self.elapsed_s:.2f}s"
        )


def analyze_repo(
    store,
    repo_id: int,
    root: Path,
    *,
    summarizer=None,
    progress: Progress | None = None,
) -> AnalysisResult:
    started = time.perf_counter()
    summarizer = summarizer or HeuristicSummarizer()

    def step(label: str) -> None:
        if progress:
            progress(label)

    step("resolving imports")
    resolution = resolve_repo(store, repo_id, root)

    step("building dependency graph")
    graph = G.build(store, repo_id)
    metrics = G.compute(graph)
    G.persist(store, metrics)

    step("inferring modules")
    inference = M.infer(store, repo_id, graph, metrics)

    step("summarising modules")
    paths = {int(r["id"]): r["path"] for r in store.all_files(repo_id)}
    cache = M.cached_summaries(store, repo_id)
    summarized = reused = 0
    for module in inference.modules:
        module.members_sha = M.members_sha(store, module, type(summarizer).__name__)
        hit = cache.get(module.members_sha)
        if hit:
            module.summary = hit
            reused += 1
        else:
            module.summary = summarizer.summarize(
                collect_context(store, module, paths)
            )
            summarized += 1

    M.persist(store, repo_id, inference.modules)

    step("linking tests to code")
    static = CV.compute_static(store, repo_id)
    dynamic = None
    report = CV.find_report(root)  # a report lying around is free signal
    if report is not None:
        try:
            dynamic = CV.ingest(store, repo_id, root, report)
        except (ValueError, OSError, ET.ParseError):
            dynamic = None  # a malformed report must not fail the analysis

    return AnalysisResult(
        resolution=resolution,
        metrics=metrics,
        inference=inference,
        coverage=static,
        dynamic=dynamic,
        summarized=summarized,
        reused=reused,
        elapsed_s=time.perf_counter() - started,
        paths=paths,
    )
