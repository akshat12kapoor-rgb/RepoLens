"""The ask pipeline: retrieve, pack, answer, verify.

    search  ->  pack  ->  prompt  ->  model  ->  validate  ->  (re-ask once)

The last step is what distinguishes this from a RAG demo. The answer is checked
against the evidence set before it is returned, and a response whose citations
mostly do not resolve is treated as a retrieval failure worth one more attempt
with a larger budget rather than something to ship.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from typing import Callable

from repolens.core.context.budget import Budget
from repolens.core.context.evidence import BODY, SKELETON, EvidenceSet
from repolens.core.context.pack import pack
from repolens.core.retrieve import plan as planner
from repolens.core.retrieve import rerank as reranker
from repolens.core.retrieve import routes
from repolens.core.retrieve.search import search
from repolens.core.synth import citations as C
from repolens.core.synth import prompts
from repolens.core.synth.model import EchoModel, LanguageModel
from repolens.core.tokens import estimate_tokens

DEFAULT_HITS = 30
RE_ASK_PRECISION = 0.3  # below this, retrieval probably failed, not the model
RE_ASK_MULTIPLIER = 1.5
MAX_OUTPUT_TOKENS = 4096
PLAN_MODES = ("off", "rules", "llm")


@dataclass
class Evidence:
    """One citable location, for the caller to render as a link."""

    path: str
    start_line: int
    end_line: int
    kind: str
    label: str = ""

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


@dataclass
class Answer:
    question: str
    text: str
    evidence: list[Evidence] = field(default_factory=list)
    evidence_set: EvidenceSet | None = None
    validation: C.ValidationReport = field(default_factory=C.ValidationReport)
    channels: dict[str, int] = field(default_factory=dict)
    model_id: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    reasked: bool = False
    degraded: str | None = None
    plan: str = ""
    rerank: str = ""

    def line(self) -> str:
        return (
            f"{self.model_id} · {self.tokens_in:,} in / {self.tokens_out:,} out · "
            f"{self.latency_ms:.0f}ms · {self.validation.line()}"
            + (" · re-asked" if self.reasked else "")
        )


def ask(
    store,
    repo_id: int,
    root: str,
    question: str,
    *,
    provider=None,
    model: LanguageModel | None = None,
    budget: Budget | None = None,
    hits: int = DEFAULT_HITS,
    mode: str = "hybrid",
    expand_graph: bool = False,
    plan_mode: str = "off",
    rerank: bool = False,
    on_evidence: Callable[[EvidenceSet], None] | None = None,
) -> Answer:
    if plan_mode not in PLAN_MODES:
        raise ValueError(f"plan_mode must be one of {PLAN_MODES}")
    started = time.perf_counter()
    model = model or EchoModel()
    budget = budget or Budget.for_model(window=model.context_window)

    the_plan = None
    if plan_mode != "off":
        intent = planner.classify(question)
        if plan_mode == "llm" and intent == planner.Intent.GENERAL:
            intent = planner.classify_with_model(model, question)
        the_plan = planner.plan(store, repo_id, question, intent=intent)
        expand_graph = expand_graph or the_plan.expand_graph

    # A reranker needs a deeper pool than the one that gets packed.
    pool = max(hits, reranker.DEFAULT_CANDIDATES) if rerank else hits
    result = search(
        store, repo_id, question, mode=mode, limit=pool, provider=provider,
        expand_graph=expand_graph, with_text=True,
    )
    rerank_line = ""
    if rerank:
        ranked, report = reranker.rerank(model, question, result.hits)
        result.hits = ranked[:hits]
        rerank_line = report.line()

    extra_items, all_modules = [], False
    if the_plan is not None:
        base = result.hits[0].score if result.hits else routes.DEFAULT_SCORE
        routed = routes.apply(store, repo_id, the_plan, base_score=base)
        result.hits = routed.hits + result.hits
        extra_items, all_modules = routed.items, routed.all_modules
        budget = _tune(budget, routed)

    answer = _attempt(store, repo_id, root, question, result, model, budget,
                      extra_items, all_modules, on_evidence)

    # A response whose citations mostly do not resolve is usually a retrieval
    # miss dressed as an answer; one retry with more room is worth the tokens.
    if (
        answer.validation.total > 0
        and answer.validation.precision < RE_ASK_PRECISION
    ):
        wider = replace(budget, total=int(budget.total * RE_ASK_MULTIPLIER))
        retry = _attempt(store, repo_id, root, question, result, model, wider,
                         extra_items, all_modules, on_evidence)
        if retry.validation.precision > answer.validation.precision:
            answer = retry
        answer.reasked = True

    answer.channels = result.channels
    notes = [n for n in (result.degraded, the_plan.note if the_plan else None) if n]
    answer.degraded = "; ".join(notes) or None
    answer.plan = the_plan.line() if the_plan else ""
    answer.rerank = rerank_line
    answer.latency_ms = (time.perf_counter() - started) * 1000
    _log(store, repo_id, answer)
    return answer


def _tune(budget: Budget, routed) -> Budget:
    changes = {}
    if routed.skeleton_share is not None:
        changes["skeleton_share"] = routed.skeleton_share
    if routed.module_share is not None:
        changes["module_share"] = routed.module_share
    return replace(budget, **changes) if changes else budget


def _attempt(store, repo_id, root, question, result, model, budget,
             extra_items=None, all_modules=False, on_evidence=None) -> Answer:
    evidence = pack(store, repo_id, root, result.hits, budget=budget,
                    query=question, extra_items=extra_items,
                    all_modules=all_modules)
    # Fires before the model is called, so a streaming caller can show which
    # files are being read while the prose is still being generated. That is
    # both better to watch and a fast way to spot bad retrieval without
    # waiting for an answer built on it.
    if on_evidence is not None:
        on_evidence(evidence)
    system, user = prompts.build(question, evidence.render())
    # Deliberately unguarded: a model failure propagates to the caller. The
    # eval harness distinguishes QuotaExhausted from a one-off failure and
    # needs both, so the decision about how to present an outage belongs to
    # the CLI and the API, not here. Both use `on_evidence` to keep the
    # retrieval work visible when the call fails.
    raw = model.complete(system, user, MAX_OUTPUT_TOKENS)
    text, validation = C.validate(raw, evidence)
    return Answer(
        question=question,
        text=text,
        evidence=_citable(evidence),
        evidence_set=evidence,
        validation=validation,
        model_id=model.model_id,
        tokens_in=estimate_tokens(system) + estimate_tokens(user),
        tokens_out=estimate_tokens(raw),
    )


def _citable(evidence: EvidenceSet) -> list[Evidence]:
    return [
        Evidence(path=i.path, start_line=i.start_line, end_line=i.end_line,
                 kind=i.kind, label=i.label)
        for i in evidence.items
        if i.path and i.kind in (BODY, SKELETON)
    ]


def _log(store, repo_id: int, answer: Answer) -> None:
    store.conn.execute(
        "INSERT INTO query_log(repo_id, question, plan_json, evidence_json, answer, "
        "tokens_in, tokens_out, latency_ms, model, created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,strftime('%s','now'))",
        (
            repo_id, answer.question,
            json.dumps({"channels": answer.channels, "reasked": answer.reasked,
                        "plan": answer.plan, "rerank": answer.rerank}),
            json.dumps([e.citation for e in answer.evidence]),
            answer.text, answer.tokens_in, answer.tokens_out,
            int(answer.latency_ms), answer.model_id,
        ),
    )
