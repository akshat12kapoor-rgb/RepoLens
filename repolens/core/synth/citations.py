"""Citation validation.

The model is asked to tag every factual claim with `[path:start-end]`. Asking is
not enough: "please cite your sources" degrades under distribution shift, and a
plausible-looking citation to a file that was never retrieved is worse than no
citation at all, because it reads as evidence.

So citations are parsed and checked against the evidence set that was actually
packed. Three outcomes:

  ok           the cited range overlaps something shown
  repaired     right file, wrong lines -- snapped to the span that was shown
  unsupported  a file that was never retrieved -- stripped and marked

This is the mechanism behind the project's "file-level evidence" claim. It is
code, not a prompt instruction, which is the entire point.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from repolens.core.context.evidence import EvidenceSet

# A path with an extension, then :N or :N-M. Anchored on the brackets so prose
# containing a colon cannot be mistaken for a citation.
CITATION = re.compile(r"\[([A-Za-z0-9_./\-]+\.[A-Za-z0-9_]+):(\d+)(?:\s*-\s*(\d+))?\]")

UNSUPPORTED_MARK = "[unsupported citation]"


@dataclass
class Citation:
    raw: str
    path: str
    start: int
    end: int
    status: str  # ok | repaired | unsupported
    snapped: tuple[int, int] | None = None


@dataclass
class ValidationReport:
    citations: list[Citation] = field(default_factory=list)
    ok: int = 0
    repaired: int = 0
    unsupported: int = 0

    @property
    def total(self) -> int:
        return len(self.citations)

    @property
    def precision(self) -> float:
        """Share of citations that resolve to something actually shown.

        A repair counts as correct: the model identified the right file and the
        span it was given, and only the line arithmetic drifted.
        """
        return (self.ok + self.repaired) / self.total if self.total else 1.0

    def line(self) -> str:
        return (
            f"{self.total} citations · {self.ok} exact · {self.repaired} repaired · "
            f"{self.unsupported} unsupported · precision {self.precision:.2f}"
        )


def parse(text: str) -> list[tuple[str, str, int, int]]:
    out = []
    for match in CITATION.finditer(text):
        path, start, end = match.group(1), int(match.group(2)), match.group(3)
        out.append((match.group(0), path, start, int(end) if end else start))
    return out


def validate(answer: str, evidence: EvidenceSet) -> tuple[str, ValidationReport]:
    report = ValidationReport()
    replacements: dict[str, str] = {}

    for raw, path, start, end in parse(answer):
        if path not in evidence.paths:
            report.citations.append(Citation(raw, path, start, end, "unsupported"))
            report.unsupported += 1
            replacements[raw] = UNSUPPORTED_MARK
            continue
        if evidence.covers(path, start, end):
            report.citations.append(Citation(raw, path, start, end, "ok"))
            report.ok += 1
            continue
        span = evidence.enclosing(path, start, end)
        if span is None:
            # Right file, but a range that overlaps nothing that was shown.
            report.citations.append(Citation(raw, path, start, end, "unsupported"))
            report.unsupported += 1
            replacements[raw] = UNSUPPORTED_MARK
            continue
        report.citations.append(
            Citation(raw, path, start, end, "repaired", snapped=span)
        )
        report.repaired += 1
        replacements[raw] = f"[{path}:{span[0]}-{span[1]}]"

    cleaned = answer
    for raw, new in replacements.items():
        cleaned = cleaned.replace(raw, new)
    return cleaned, report


def unsupported_paths(report: ValidationReport) -> list[str]:
    return sorted({c.path for c in report.citations if c.status == "unsupported"})
