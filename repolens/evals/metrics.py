"""Retrieval metrics.

Every metric here is deterministic and needs no model call, so the whole suite
runs in seconds for free. That is the point: tuning fusion weights or packer
heuristics against an LLM-judged score is slow, expensive and noisy, while
these numbers move the moment retrieval actually changes.

Metrics are computed over the ranked list of distinct *files*, not chunks. A
question is answered by locations, and three chunks from the right file is one
correct answer, not three.
"""

from __future__ import annotations

import fnmatch
from dataclasses import asdict, dataclass


def ranked_files(hits) -> list[str]:
    """Distinct file paths in hit order."""
    return list(dict.fromkeys(h.path for h in hits))


def recall_at_k(files: list[str], expected: list[str], k: int) -> float:
    if not expected:
        return 1.0
    top = set(files[:k])
    return sum(1 for e in expected if e in top) / len(expected)


def mrr(files: list[str], expected: list[str]) -> float:
    """Reciprocal rank of the first expected file. 0 if none appear."""
    wanted = set(expected)
    for i, path in enumerate(files, start=1):
        if path in wanted:
            return 1.0 / i
    return 0.0


def precision_at_k(files: list[str], relevant: list[str], k: int) -> float:
    if not files[:k]:
        return 0.0
    allowed = set(relevant)
    return sum(1 for f in files[:k] if f in allowed) / len(files[:k])


def noise_at_k(files: list[str], forbidden: list[str], k: int) -> float:
    """Fraction of the top k matching a must_not_cite glob."""
    top = files[:k]
    if not top or not forbidden:
        return 0.0
    return sum(
        1 for f in top if any(fnmatch.fnmatch(f, pat) for pat in forbidden)
    ) / len(top)


@dataclass
class CaseScore:
    case_id: str
    mode: str
    recall_at_5: float
    recall_at_10: float
    mrr: float
    precision_at_10: float
    noise_at_10: float
    first_hit_rank: int | None
    top_files: list[str]
    latency_ms: float

    def as_dict(self) -> dict:
        return asdict(self)


def score_case(case: dict, hits, mode: str, latency_ms: float) -> CaseScore:
    files = ranked_files(hits)
    must = case.get("must_cite", [])
    nice = case.get("nice_to_cite", [])
    forbidden = case.get("must_not_cite", [])
    wanted = set(must)
    first = next((i for i, f in enumerate(files, 1) if f in wanted), None)
    return CaseScore(
        case_id=case["id"],
        mode=mode,
        recall_at_5=recall_at_k(files, must, 5),
        recall_at_10=recall_at_k(files, must, 10),
        mrr=mrr(files, must),
        precision_at_10=precision_at_k(files, must + nice, 10),
        noise_at_10=noise_at_k(files, forbidden, 10),
        first_hit_rank=first,
        top_files=files[:10],
        latency_ms=latency_ms,
    )


AGGREGATED = ("recall_at_5", "recall_at_10", "mrr", "precision_at_10",
              "noise_at_10", "latency_ms")


def aggregate(scores: list[CaseScore]) -> dict[str, float]:
    if not scores:
        return {}
    out = {m: sum(getattr(s, m) for s in scores) / len(scores) for m in AGGREGATED}
    out["found_at_10"] = sum(1 for s in scores if s.recall_at_10 > 0) / len(scores)
    return out


# -- answer scoring -----------------------------------------------------------


@dataclass
class AnswerScore:
    case_id: str
    citation_precision: float   # share of citations resolving to shown evidence
    citation_recall: float      # share of must_cite files the answer cites
    unsupported: int
    n_citations: int
    context_precision: float    # share of packed tokens from expected files
    tokens_in: int
    latency_ms: float

    def as_dict(self) -> dict:
        return asdict(self)


def score_answer(case: dict, answer) -> AnswerScore:
    must = case.get("must_cite", [])
    cited = {c.path for c in answer.validation.citations if c.status != "unsupported"}
    recall = (sum(1 for m in must if m in cited) / len(must)) if must else 1.0

    # Only file-attributed items count. The repo card and module summaries
    # belong in every answer and have no path, so scoring them as off-target
    # would punish the packer for doing tier 0 and 1 correctly.
    packed = [
        i for i in (answer.evidence_set.items if answer.evidence_set else [])
        if i.path
    ]
    total_tokens = sum(i.n_tokens for i in packed) or 1
    wanted = set(must) | set(case.get("nice_to_cite", []))
    on_target = sum(i.n_tokens for i in packed if i.path in wanted)

    return AnswerScore(
        case_id=case["id"],
        citation_precision=answer.validation.precision,
        citation_recall=recall,
        unsupported=answer.validation.unsupported,
        n_citations=answer.validation.total,
        context_precision=on_target / total_tokens,
        tokens_in=answer.tokens_in,
        latency_ms=answer.latency_ms,
    )


ANSWER_METRICS = ("citation_precision", "citation_recall", "context_precision",
                  "tokens_in", "latency_ms")


def aggregate_answers(scores: list[AnswerScore]) -> dict[str, float]:
    if not scores:
        return {}
    out = {m: sum(getattr(s, m) for s in scores) / len(scores) for m in ANSWER_METRICS}
    out["unsupported_total"] = sum(s.unsupported for s in scores)
    return out
