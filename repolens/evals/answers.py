"""Answer-quality evaluation.

Citation precision answers "did the model cite code it was shown?" -- it cannot
answer "is the answer *right*?". A model can cite a real, shown span and still
say the wrong thing about it. This module scores correctness with checks that
need no judge model, so a run is free to repeat and cannot drift with a judge's
mood:

  fact_recall     the answer states each fact the case lists (substring match,
                  with alternatives); a deliberately blunt instrument
  forbidden       the answer falls into a listed trap (a hallucination bait)
  claim_support   identifiers an answer puts in backticks next to a citation
                  must actually appear in the cited lines -- this is what
                  catches "right file, wrong claim". Names inside an "(e.g., ...)"
                  aside are illustrations, not claims, and are skipped -- which
                  also means a fabricated name can hide there; the check is a
                  floor on honesty, not a proof of it
  file set        for "what imports X" questions: precision/recall against the
                  exact set, ground-truthed with grep
  abstention      when the repo does not contain the answer, saying so is the
                  right answer and a confident one is a failure

Model replies are cached by a hash of the full prompt, so a run is resumable
after a rate-limit, re-scoring costs nothing, and a cached run can gate CI.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from repolens.core.store.db import Store
from repolens.core.synth import citations as C
from repolens.core.synth.model import QuotaExhausted

RUNS_DIR = Path("evals/runs")
CACHE_DIR = Path("evals/cache")

MIN_FILE_PRECISION = 0.8  # extra files named beyond the true set are hallucinated edges

_ABSTAIN = re.compile(
    r"\b(does not|doesn't|do not|don't|did not|not (?:contain|include|provide|implement|"
    r"support|present|found|mention|available|part of)|no (?:evidence|mention|code|support|"
    r"built-in|native|reference|such)|cannot|can't|unable to|there is no|isn't|"
    r"is not (?:implemented|supported|present|included))\b", re.I)
_FILE = re.compile(r"[\w][\w./-]*\.(?:py|pyi|tsx?|jsx?|go|rs|java)\b")
_BACKTICK = re.compile(r"`([^`\n]+)`")
# An aside that offers an example ("(e.g., `FOO__BAR` sets ...)") illustrates a
# rule; it is not a claim that the name exists in the cited lines.
_EXAMPLE_ASIDE = re.compile(r"\((?:e\.g\.|for example|for instance|such as)[^()]*\)", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z`*\-\[])|\n+")


# -- reply cache --------------------------------------------------------------


class ReplayMiss(RuntimeError):
    """A replay-only run needed a model reply that was never recorded."""


def _slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)


class CachingModel:
    """Wrap a model so each distinct prompt is paid for once.

    The key covers the model id, token limit, system and user text -- i.e. the
    whole prompt. Change anything that alters what the model sees (packing,
    ranking, prompts) and the key changes, so a stale reply can never be scored
    as if it belonged to new behaviour.
    """

    def __init__(self, inner=None, cache_dir: Path = CACHE_DIR, *,
                 model_id: str | None = None, context_window: int | None = None):
        if inner is None and not (model_id and context_window):
            raise ValueError("replay-only needs model_id and context_window")
        self.inner = inner
        self.model_id = model_id or inner.model_id
        self.context_window = context_window or inner.context_window
        self.dir = Path(cache_dir) / _slug(self.model_id)
        self.hits = self.calls = 0

    def _path(self, system: str, user: str, max_tokens: int) -> Path:
        key = hashlib.sha256(
            f"{self.model_id}\0{max_tokens}\0{system}\0{user}".encode()).hexdigest()
        return self.dir / f"{key[:20]}.json"

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> str:
        path = self._path(system, user, max_tokens)
        if path.is_file():
            self.hits += 1
            return json.loads(path.read_text())["reply"]
        if self.inner is None:
            raise ReplayMiss(f"no recorded reply for this prompt ({path.name})")
        reply = self.inner.complete(system, user, max_tokens)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "meta.json").write_text(json.dumps(
            {"model_id": self.model_id, "context_window": self.context_window}))
        path.write_text(json.dumps({"reply": reply, "recorded_at": int(time.time())}))
        self.calls += 1
        return reply

    @classmethod
    def replay(cls, cache_dir: Path = CACHE_DIR, model_id: str | None = None) -> "CachingModel":
        """A replay-only model from what is on disk (the sole recorded model if
        `model_id` is not given)."""
        cache_dir = Path(cache_dir)
        metas = sorted(cache_dir.glob("*/meta.json"))
        if model_id:
            metas = [m for m in metas if m.parent.name == _slug(model_id)]
        if len(metas) != 1:
            raise FileNotFoundError(
                f"expected exactly one recorded model in {cache_dir}, found {len(metas)}"
                + ("" if model_id else " (pass --model-id)"))
        meta = json.loads(metas[0].read_text())
        return cls(None, cache_dir, model_id=meta["model_id"],
                   context_window=meta["context_window"])


# -- scoring ------------------------------------------------------------------


@dataclass
class AnswerQuality:
    case_id: str
    passed: bool = False
    failures: list[str] = field(default_factory=list)
    fact_recall: float | None = None
    missing: list[str] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    claim_support: float | None = None
    claims_checked: int = 0
    unsupported_claims: list[str] = field(default_factory=list)
    file_precision: float | None = None
    file_recall: float | None = None
    extra_files: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    abstained: bool | None = None
    citation_precision: float = 0.0
    citation_recall: float = 1.0
    unsupported: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    plan: str = ""
    rerank: str = ""
    error: str | None = None
    answer: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _groups(items) -> list[list[str]]:
    return [[g] if isinstance(g, str) else list(g) for g in items or []]


_CITATION = re.compile(r"\[[^\]\s]+:\d+(?:-\d+)?\]")


def prose(text: str) -> str:
    """The answer with its `[path:start-end]` citation markers removed.

    A required fact must be *stated*. Matching against the raw text let an answer
    satisfy "mentions blueprints" with nothing more than a citation to
    `src/flask/blueprints.py` -- the stand-in model, which only emits citations,
    passed two coverage cases that way.
    """
    return _CITATION.sub(" ", text)


def fact_check(text: str, must_mention) -> tuple[float | None, list[str]]:
    groups = _groups(must_mention)
    if not groups:
        return None, []
    low = prose(text).lower()
    missing = [" | ".join(g) for g in groups if not any(a.lower() in low for a in g)]
    return (len(groups) - len(missing)) / len(groups), missing


def forbidden_hits(text: str, must_not_mention) -> list[str]:
    low = text.lower()
    return [" | ".join(g) for g in _groups(must_not_mention)
            if any(a.lower() in low for a in g)]


def cited_text(evidence_set, path: str, start: int, end: int) -> str:
    """The text of what was shown for `path` within [start, end].

    A body item is sliced to the cited lines. A skeleton's text has bodies
    elided, so its line numbers do not index into it; it is taken whole, which
    is what the model actually saw for that file.
    """
    parts = []
    for item in evidence_set.items:
        if item.path != path or item.start_line is None:
            continue
        if item.end_line < start or item.start_line > end:
            continue
        if item.kind == "body":
            lines = item.text.split("\n")
            lo, hi = max(start, item.start_line), min(end, item.end_line)
            parts.append("\n".join(lines[lo - item.start_line:hi - item.start_line + 1]))
        else:
            parts.append(item.text)
    return "\n".join(parts)


def _identifier(raw: str) -> str | None:
    """A backticked token worth checking: a code name, not a path or a phrase."""
    token = raw.strip().rstrip("()").strip()
    if not token or "/" in token or " " in token or token.endswith((".py", ".md", ".toml")):
        return None
    if not re.fullmatch(r"[A-Za-z_][\w.]*", token):
        return None
    return token.rsplit(".", 1)[-1] if "." in token else token


def claim_support(text: str, evidence_set) -> tuple[int, int, list[str]]:
    """(supported, checked, unsupported) for identifiers named beside a citation.

    A sentence that cites lines and names `SecureCookieSessionInterface` is
    claiming that name lives there. If the name is absent from the cited lines,
    the claim is unsupported even though the citation itself resolves.
    """
    if evidence_set is None:
        return 0, 0, []
    supported, checked, bad = 0, 0, []
    for sentence in _SENTENCE.split(text):
        cites = C.parse(sentence)
        if not cites:
            continue
        shown = "\n".join(cited_text(evidence_set, p, s, e) for _, p, s, e in cites)
        for raw in _BACKTICK.findall(_EXAMPLE_ASIDE.sub("", sentence)):
            ident = _identifier(raw)
            if ident is None:
                continue
            checked += 1
            if re.search(rf"\b{re.escape(ident)}\b", shown):
                supported += 1
            else:
                bad.append(f"{raw} @ {cites[0][1]}:{cites[0][2]}-{cites[0][3]}")
    return supported, checked, bad


def mentioned_files(text: str, known_paths: list[str], exclude: set[str]) -> set[str]:
    """Files named in prose or citations, bare names resolved when unambiguous."""
    found = set()
    for token in set(_FILE.findall(text)):
        if token in known_paths:
            found.add(token)
            continue
        matches = [p for p in known_paths if p.endswith("/" + token)]
        found.add(matches[0] if len(matches) == 1 else token)
    return found - exclude


_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")


def _subject_files(question: str, known: list[str]) -> set[str]:
    """Files the question itself names, by path, file name or dotted module.

    "What imports flask.sessions?" must not count sessions.py against an answer
    that mentions it -- the question put it there.
    """
    dotted = _DOTTED.findall(question)
    out = set()
    for path in known:
        module = path.rsplit(".", 1)[0].replace("/", ".")
        if (path in question or path.rsplit("/", 1)[-1] in question
                or any(module == d or module.endswith("." + d) for d in dotted)):
            out.add(path)
    return out


def score(case: dict, answer, known_paths: list[str] | None = None) -> AnswerQuality:
    text = answer.text
    q = AnswerQuality(
        case_id=case["id"], answer=text, citation_precision=answer.validation.precision,
        unsupported=answer.validation.unsupported, tokens_in=answer.tokens_in,
        tokens_out=answer.tokens_out, latency_ms=answer.latency_ms,
        plan=answer.plan, rerank=answer.rerank,
    )
    failures = q.failures

    must = case.get("must_cite", [])
    cited = {c.path for c in answer.validation.citations if c.status != "unsupported"}
    q.citation_recall = (sum(1 for m in must if m in cited) / len(must)) if must else 1.0
    if q.citation_recall < 1.0:
        failures.append(f"does not cite {sorted(set(must) - cited)}")
    if q.unsupported:
        failures.append(f"{q.unsupported} unsupported citation(s)")

    q.fact_recall, q.missing = fact_check(text, case.get("must_mention"))
    threshold = case.get("min_fact_recall", 1.0)
    if q.fact_recall is not None and q.fact_recall < threshold:
        failures.append(f"missing facts: {q.missing}")

    q.forbidden = forbidden_hits(text, case.get("must_not_mention"))
    if q.forbidden:
        failures.append(f"fell for trap: {q.forbidden}")

    ok, checked, bad = claim_support(text, answer.evidence_set)
    q.claims_checked, q.unsupported_claims = checked, bad
    q.claim_support = ok / checked if checked else None
    if bad and case.get("strict_claims", False):
        failures.append(f"unsupported claims: {bad}")

    expect = case.get("expect_files")
    if expect:
        known = known_paths or []
        subject = _subject_files(case["question"], known)
        got = mentioned_files(text, known, subject - set(expect))
        want = set(expect)
        q.file_recall = len(got & want) / len(want)
        q.file_precision = len(got & want) / len(got) if got else 0.0
        q.missing_files = sorted(want - got)
        q.extra_files = sorted(got - want)
        if q.file_recall < 1.0:
            failures.append(f"missing files: {q.missing_files}")
        if q.file_precision < case.get("min_file_precision", MIN_FILE_PRECISION):
            failures.append(f"extra files named: {q.extra_files}")

    if case.get("expect_abstain"):
        q.abstained = bool(_ABSTAIN.search(text))
        if not q.abstained:
            failures.append("answered confidently; the repo does not contain this")

    q.passed = not failures
    return q


def aggregate(scores: list[AnswerQuality]) -> dict[str, float]:
    ran = [s for s in scores if s.error is None]

    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    out = {
        "n_cases": len(scores), "n_errors": len(scores) - len(ran),
        "pass_rate": sum(s.passed for s in ran) / len(ran) if ran else 0.0,
        "fact_recall": mean(s.fact_recall for s in ran),
        "claim_support": mean(s.claim_support for s in ran),
        "claims_checked": sum(s.claims_checked for s in ran),
        "file_precision": mean(s.file_precision for s in ran),
        "file_recall": mean(s.file_recall for s in ran),
        "abstention": mean(float(s.abstained) for s in ran if s.abstained is not None),
        "citation_precision": mean(s.citation_precision for s in ran),
        "citation_recall": mean(s.citation_recall for s in ran),
        "unsupported_total": sum(s.unsupported for s in ran),
        "forbidden_total": sum(len(s.forbidden) for s in ran),
        "tokens_in": mean(s.tokens_in for s in ran),
        "latency_ms": mean(s.latency_ms for s in ran),
    }
    return {k: v for k, v in out.items() if v is not None}


# -- running ------------------------------------------------------------------


@dataclass
class AnswerRun:
    tag: str
    scores: list[AnswerQuality]
    aggregate: dict
    meta: dict

    def to_json(self) -> dict:
        return {"tag": self.tag, "meta": self.meta, "aggregate": self.aggregate,
                "cases": [s.as_dict() for s in self.scores]}


def run(cases_path: Path, repo: Path, *, tag: str, model, provider=None,
        plan_mode: str = "off", rerank: bool = False, budget=None,
        hits: int = 30, only: list[str] | None = None) -> AnswerRun:
    from repolens.core.synth.answer import ask
    from repolens.evals.runner import check_fixture, load_cases

    fixture, cases = load_cases(cases_path)
    if only:
        cases = [c for c in cases if c["id"] in only]
    warning = check_fixture(repo, fixture)
    store = Store.open(repo)
    repo_id = store.upsert_repo(str(Path(repo).resolve()))
    known = [r["path"] for r in store.all_files(repo_id)]

    scores: list[AnswerQuality] = []
    exhausted: str | None = None
    for case in cases:
        if exhausted:  # every further call would fail the same way
            scores.append(AnswerQuality(case_id=case["id"], error=exhausted,
                                        failures=["not run: quota exhausted"]))
            continue
        try:
            answer = ask(store, repo_id, str(repo), case["question"], provider=provider,
                         model=model, budget=budget, hits=hits,
                         plan_mode=plan_mode, rerank=rerank)
            scores.append(score(case, answer, known))
        except QuotaExhausted as exc:
            exhausted = f"QuotaExhausted: {exc}"
            scores.append(AnswerQuality(case_id=case["id"], error=exhausted,
                                        failures=["no answer: quota exhausted"]))
        except Exception as exc:  # one failed call must not discard the run
            scores.append(AnswerQuality(
                case_id=case["id"], error=f"{type(exc).__name__}: {str(exc)[:160]}",
                failures=[f"no answer: {type(exc).__name__}"]))
    store.close()

    meta = {
        "cases_file": str(cases_path), "repo": str(repo), "fixture": fixture,
        "model": getattr(model, "model_id", None), "plan": plan_mode,
        "rerank": rerank, "budget": getattr(budget, "total", None), "hits": hits,
        "warning": warning, "timestamp": int(time.time()), "tag": tag,
        "cache_hits": getattr(model, "hits", None),
        "model_calls": getattr(model, "calls", None),
    }
    return AnswerRun(tag=tag, scores=scores, aggregate=aggregate(scores), meta=meta)


def save(result: AnswerRun, runs_dir: Path = RUNS_DIR) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{result.meta['timestamp']}-answers-{result.tag}.json"
    path.write_text(json.dumps(result.to_json(), indent=2))
    return path


def load(ref: str, runs_dir: Path = RUNS_DIR) -> dict:
    direct = Path(ref)
    if direct.is_file():
        return json.loads(direct.read_text())
    matches = sorted(Path(runs_dir).glob(f"*-answers-{ref}.json"))
    if not matches:
        raise FileNotFoundError(f"no answer run found for {ref!r}")
    return json.loads(matches[-1].read_text())


def sign_test(improved: int, regressed: int) -> float | None:
    """Exact two-sided sign test on the cases that changed outcome.

    Ties carry no information, so only flips count. With a handful of cases the
    answer is nearly always "cannot tell": 3 improvements and 0 regressions is
    p=0.25. That is the point -- a delta table with no sense of how little it can
    show invites a model swap to be declared a win on three cases.
    """
    n = improved + regressed
    if n == 0:
        return None
    from math import comb

    k = min(improved, regressed)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def diff(before: dict, after: dict) -> dict:
    """Aggregate deltas plus every case whose outcome changed.

    An average that improves while a case regresses is not an improvement, so the
    cases that flipped pass/fail are listed on their own.
    """
    b, a = before["aggregate"], after["aggregate"]
    metrics = {m: {"before": b.get(m), "after": a.get(m),
                   "delta": (a[m] - b[m]) if m in a and m in b else None}
               for m in sorted(set(a) | set(b))}
    bc = {c["case_id"]: c for c in before["cases"]}
    ac = {c["case_id"]: c for c in after["cases"]}
    flipped = []
    paired = 0
    for case_id in sorted(set(bc) & set(ac)):
        if bc[case_id].get("error") or ac[case_id].get("error"):
            continue  # a case that could not run is not a pass or a fail
        paired += 1
        if bc[case_id]["passed"] != ac[case_id]["passed"]:
            flipped.append({"case_id": case_id, "before": bc[case_id]["passed"],
                            "after": ac[case_id]["passed"],
                            "failures": ac[case_id]["failures"]})
    improved = sum(1 for f in flipped if f["after"])
    regressed = len(flipped) - improved
    return {"metrics": metrics, "flipped": flipped, "paired": paired,
            "improved": improved, "regressed": regressed,
            "unchanged": paired - len(flipped), "p_sign": sign_test(improved, regressed)}
