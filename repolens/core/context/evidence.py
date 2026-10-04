"""The evidence set: exactly what the model was shown.

Every item carries the precise `(path, start_line, end_line)` it claims. That
tuple is the citation format, the validator's ground truth, and what the UI
renders as a click-through. Nothing reaches the model that is not in here, so
"was this claim supported?" is a set-membership question rather than a guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CARD = "card"
MODULE = "module"
SKELETON = "skeleton"
BODY = "body"
HEADER = "header"
GRAPH = "graph"
COVERAGE = "coverage"


@dataclass
class EvidenceItem:
    kind: str
    text: str
    n_tokens: int
    path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    chunk_ids: tuple[int, ...] = ()
    score: float = 0.0
    label: str = ""

    @property
    def citation(self) -> str | None:
        if self.path is None or self.start_line is None:
            return None
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def heading(self) -> str:
        if self.kind == CARD:
            return "### repository card"
        if self.kind == MODULE:
            return f"### module: {self.label}"
        if self.kind == COVERAGE:
            return f"### test coverage: {self.label}"
        if self.kind == GRAPH:
            return f"### dependency graph: {self.label}"
        suffix = {SKELETON: " (declarations only, bodies elided)",
                  HEADER: " (heading only)"}.get(self.kind, "")
        label = f" — {self.label}" if self.label else ""
        return f"### [{self.citation}]{label}{suffix}"


@dataclass
class PackReport:
    budget: int = 0
    used: int = 0
    considered: int = 0
    packed: int = 0
    demoted: int = 0
    dropped: int = 0
    by_tier: dict[str, int] = field(default_factory=dict)

    def line(self) -> str:
        tiers = " · ".join(f"{k} {v}" for k, v in self.by_tier.items() if v)
        return (
            f"{self.used:,}/{self.budget:,} tokens ({self.used / max(self.budget, 1):.0%}) · "
            f"{self.packed} items ({tiers}) · {self.demoted} demoted · {self.dropped} dropped"
        )


@dataclass
class EvidenceSet:
    items: list[EvidenceItem] = field(default_factory=list)
    report: PackReport = field(default_factory=PackReport)

    def __len__(self) -> int:
        return len(self.items)

    @property
    def paths(self) -> set[str]:
        return {i.path for i in self.items if i.path}

    def spans_for(self, path: str) -> list[tuple[int, int]]:
        return [
            (i.start_line, i.end_line)
            for i in self.items
            if i.path == path and i.start_line is not None
        ]

    def covers(self, path: str, start: int, end: int) -> bool:
        """True only when the cited range lies wholly inside something shown.

        Containment, not overlap. A citation of 138-260 against a span of
        100-140 overlaps, but lines 141-260 were never shown -- treating that as
        exact would let the model claim unseen code by widening a range that
        starts in the right place.
        """
        return any(
            s_start <= start and end <= s_end
            for s_start, s_end in self.spans_for(path)
        )

    def enclosing(self, path: str, start: int, end: int) -> tuple[int, int] | None:
        """The shown span a citation should be snapped to, if any overlaps."""
        best, best_overlap = None, 0
        for s_start, s_end in self.spans_for(path):
            overlap = min(end, s_end) - max(start, s_start) + 1
            if overlap > best_overlap:
                best, best_overlap = (s_start, s_end), overlap
        return best

    def render(self) -> str:
        blocks = []
        for item in self.items:
            blocks.append(f"{item.heading()}\n{item.text}")
        return "\n\n".join(blocks)
