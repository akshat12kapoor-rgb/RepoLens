"""Model rerank: one call that regrades the top candidates.

Fusion ranks by how well text matches the question's words. A model can read
`path:lines · qualname · first line` for 50 candidates at once and say which ones
actually answer the question -- one round trip, a couple of thousand tokens.

Two rules keep it safe:
  * it only *reorders*. Candidates are never added or invented, so every packed
    span is still a real indexed span and the citation contract is untouched.
  * it fails open. A bad reply, a timeout or an API error leaves the original
    order in place and says so, because a flaky reranker must not be able to
    make retrieval worse than not having one.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace

DEFAULT_CANDIDATES = 50
MAX_HEADER_CHARS = 160

SYSTEM = (
    "You grade code search results for relevance to a question about a codebase.\n"
    "Each candidate is numbered. Grade every candidate 0-3:\n"
    "3 = contains the code that directly answers the question\n"
    "2 = closely related: the caller, callee, or definition around the answer\n"
    "1 = weakly related\n"
    "0 = unrelated\n"
    'Reply with only a JSON array like [{"id": 1, "grade": 3}, ...] covering the '
    "candidates you can grade. No prose."
)


@dataclass
class RerankReport:
    candidates: int = 0
    graded: int = 0
    moved: int = 0  # candidates whose position changed
    error: str | None = None

    def line(self) -> str:
        if self.error:
            return f"rerank skipped ({self.error})"
        return f"rerank {self.graded}/{self.candidates} graded, {self.moved} moved"


def header(hit) -> str:
    first = ""
    for line in (hit.text or "").split("\n"):
        line = line.strip()
        if line:
            first = line
            break
    name = hit.qualname or hit.label or ""
    out = f"{hit.path}:{hit.start_line}-{hit.end_line}"
    if name:
        out += f" · {name}"
    if first and first != name:
        out += f" · {first}"
    return out[:MAX_HEADER_CHARS]


def parse_grades(reply: str, n: int) -> dict[int, int]:
    """Extract {id: grade} from a model reply, tolerating fences and chatter."""
    match = re.search(r"\[.*\]", reply, re.S)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    grades: dict[int, int] = {}
    if not isinstance(data, list):
        return {}
    for entry in data:
        if not isinstance(entry, dict):
            continue
        try:
            ident, grade = int(entry["id"]), int(entry["grade"])
        except (KeyError, TypeError, ValueError):
            continue
        if 1 <= ident <= n and 0 <= grade <= 3:
            grades[ident] = grade
    return grades


def rerank(model, question: str, hits: list, *,
           candidates: int = DEFAULT_CANDIDATES) -> tuple[list, RerankReport]:
    pool = hits[:candidates]
    rest = hits[candidates:]
    report = RerankReport(candidates=len(pool))
    if len(pool) < 2:
        return hits, report

    listing = "\n".join(f"{i}. {header(h)}" for i, h in enumerate(pool, start=1))
    user = f"Question: {question}\n\nCandidates:\n{listing}"
    try:
        reply = model.complete(SYSTEM, user, 2048)
    except Exception as exc:  # fail open: never worse than no rerank
        report.error = f"{type(exc).__name__}"
        return hits, report

    grades = parse_grades(reply, len(pool))
    report.graded = len(grades)
    if not grades:
        report.error = "unparseable reply"
        return hits, report

    # Ungraded candidates keep their place relative to graded ones by taking a
    # neutral grade, rather than being demoted for the model's omission.
    neutral = 1
    order = sorted(range(len(pool)),
                   key=lambda i: (-grades.get(i + 1, neutral), i))
    # The packer orders spans by score, not list position, so a reorder alone
    # would change nothing. Re-deal the existing scores in the new order: the
    # scale and the multiset of scores stay what fusion produced.
    scores = sorted((h.score for h in pool), reverse=True)
    reordered = [replace(pool[i], score=scores[k]) for k, i in enumerate(order)]
    report.moved = sum(1 for k, i in enumerate(order) if k != i)
    return reordered + rest, report
