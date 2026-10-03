"""Symbol-aware chunking.

This is the highest-leverage decision in the index. Fixed-size windows split
functions mid-body, which produces citations pointing at half a thought and
embeddings that average two unrelated ideas. Chunking on the AST means a chunk
is a thing a person would name.

Invariant: `chunk.text` is the exact source span for `[start_line, end_line]`,
byte for byte. Nothing is prepended, reformatted or elided. Citation accuracy
is a property of the index, not something recovered later by matching strings.
Retrieval re-attaches the file's import header at read time instead.

Three region types come out of a file:
  * symbol   - one top-level definition, whole
  * split    - part N of a definition too large to fit
  * module   - top-level code between definitions (imports, constants, main)
"""

from __future__ import annotations

import hashlib
import re

from repolens.core.tokens import CHARS_PER_TOKEN
from repolens.core.types import Chunk, ParsedFile

MAX_TOKENS = 1200  # ceiling for a single chunk
# A region under COALESCE_BELOW is too small to embed well on its own and may
# merge with a neighbour -- but only up to COALESCE_TARGET, well under the hard
# ceiling. Merging all the way to MAX_TOKENS would swallow substantial
# definitions into omnibus chunks and cost the symbol-level citation that is
# the whole point of parsing.
COALESCE_BELOW = 120
COALESCE_TARGET = 400
WINDOW_OVERLAP = 3  # lines, applied only to unparsed files
# Defensive only. Progress is guaranteed (_furthest_line always advances the
# cursor), and the walker's 1 MB file cap bounds this well below the limit.
MAX_SPLIT_PARTS = 2000

_MD_HEADING = re.compile(r"^#{1,6} ")


class _LineIndex:
    """O(1) token estimates for any line range, via prefix sums."""

    def __init__(self, lines: list[str]):
        self.lines = lines
        self.prefix = [0] * (len(lines) + 1)
        for i, line in enumerate(lines):
            self.prefix[i + 1] = self.prefix[i] + len(line) + 1

    def tokens(self, start: int, end: int) -> int:
        """Estimated tokens for 1-based inclusive line range [start, end]."""
        if end < start:
            return 0
        start = max(start, 1)
        end = min(end, len(self.lines))
        chars = self.prefix[end] - self.prefix[start - 1]
        return int(chars / CHARS_PER_TOKEN) + (end - start + 1) // 4 + 1

    def text(self, start: int, end: int) -> str:
        return "\n".join(self.lines[start - 1 : end])

    def blank(self, start: int, end: int) -> bool:
        return not any(self.lines[i].strip() for i in range(start - 1, min(end, len(self.lines))))


def chunk_file(path: str, text: str, parsed: ParsedFile) -> list[Chunk]:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        return []
    idx = _LineIndex(lines)

    if not parsed.symbols:
        regions = _window_regions(path, idx)
    else:
        regions = _symbol_regions(parsed, idx, len(lines))

    regions = _coalesce(regions, idx)
    return _emit(path, parsed, regions, idx)


# -- region construction ------------------------------------------------------


class _Region:
    __slots__ = ("start", "end", "symbol_index", "label", "atomic")

    def __init__(self, start, end, symbol_index=None, label="", atomic=False):
        self.start = start
        self.end = end
        self.symbol_index = symbol_index
        self.label = label
        self.atomic = atomic  # a split part; never merged with a neighbour


def _symbol_regions(parsed: ParsedFile, idx: _LineIndex, n_lines: int) -> list[_Region]:
    top = sorted(
        (i for i, s in enumerate(parsed.symbols) if s.parent_index is None),
        key=lambda i: parsed.symbols[i].start_line,
    )
    regions: list[_Region] = []
    cursor = 1
    for i in top:
        sym = parsed.symbols[i]
        if sym.start_line > cursor:
            regions.extend(_module_regions(cursor, sym.start_line - 1, idx))
        if sym.end_line >= sym.start_line:
            regions.extend(_symbol_region(parsed, i, idx))
        cursor = max(cursor, sym.end_line + 1)
    if cursor <= n_lines:
        regions.extend(_module_regions(cursor, n_lines, idx))
    return regions


def _symbol_region(parsed: ParsedFile, i: int, idx: _LineIndex) -> list[_Region]:
    sym = parsed.symbols[i]
    if idx.tokens(sym.start_line, sym.end_line) <= MAX_TOKENS:
        return [_Region(sym.start_line, sym.end_line, i, sym.name)]

    # Too big: break it at its own children (methods of a class, nested defs),
    # falling back to line packing where a single child is itself oversized.
    splits = sorted(
        parsed.symbols[c].start_line
        for c in sym.children
        if sym.start_line < parsed.symbols[c].start_line <= sym.end_line
    )
    parts = _pack(sym.start_line, sym.end_line, splits, idx)
    n = len(parts)
    return [
        _Region(s, e, i, f"{sym.name} (part {k + 1}/{n})", atomic=True)
        for k, (s, e) in enumerate(parts)
    ]


def _module_regions(start: int, end: int, idx: _LineIndex) -> list[_Region]:
    """Top-level code between definitions: imports, constants, `if __main__`."""
    if idx.blank(start, end):
        return []
    if idx.tokens(start, end) <= MAX_TOKENS:
        return [_Region(start, end, None, "module")]
    splits = [
        ln
        for ln in range(start + 1, end + 1)
        if idx.lines[ln - 1] and not idx.lines[ln - 1][:1].isspace()
    ]
    parts = _pack(start, end, splits, idx)
    n = len(parts)
    return [
        _Region(s, e, None, f"module (part {k + 1}/{n})", atomic=True)
        for k, (s, e) in enumerate(parts)
    ]


def _window_regions(path: str, idx: _LineIndex) -> list[_Region]:
    """No grammar: pack on structural breaks, with a little overlap for recall."""
    n = len(idx.lines)
    if path.lower().endswith((".md", ".mdx")):
        splits = [ln for ln in range(2, n + 1) if _MD_HEADING.match(idx.lines[ln - 1])]
    else:
        splits = [
            ln
            for ln in range(2, n + 1)
            if not idx.lines[ln - 2].strip() and idx.lines[ln - 1].strip()
        ]
    parts = _pack(1, n, splits, idx)
    out: list[_Region] = []
    for k, (s, e) in enumerate(parts):
        if k:
            # Bridge concepts across the seam, but never at the cost of the
            # ceiling: give back as much overlap as the budget allows.
            back = WINDOW_OVERLAP
            while back and idx.tokens(s - back, e) > MAX_TOKENS:
                back -= 1
            s = max(1, s - back)
        if not idx.blank(s, e):
            out.append(_Region(s, e, None, "text", atomic=True))
    return out


def _pack(start: int, end: int, splits: list[int], idx: _LineIndex) -> list[tuple[int, int]]:
    """Greedily fill [start, end] up to MAX_TOKENS, breaking at `splits` where possible."""
    parts: list[tuple[int, int]] = []
    candidates = [s for s in splits if start < s <= end]
    cursor = start
    pos = 0
    while cursor <= end and len(parts) < MAX_SPLIT_PARTS:
        if idx.tokens(cursor, end) <= MAX_TOKENS:
            parts.append((cursor, end))  # the rest fits; don't fragment a tail
            break
        while pos < len(candidates) and candidates[pos] <= cursor:
            pos += 1
        best = None
        look = pos
        while look < len(candidates) and idx.tokens(cursor, candidates[look] - 1) <= MAX_TOKENS:
            best = candidates[look]
            look += 1
        if best is None:
            stop = _furthest_line(cursor, end, idx)
            parts.append((cursor, stop))
            cursor = stop + 1
        else:
            parts.append((cursor, best - 1))
            cursor = best
    # A leftover tail is dropped rather than folded into the last part:
    # growing a part past the ceiling is exactly the failure the ceiling exists
    # to prevent, and it produced 35k-token chunks before this was fixed.
    return parts


def _furthest_line(start: int, end: int, idx: _LineIndex) -> int:
    """Largest e in [start, end] with tokens(start..e) <= MAX_TOKENS (>= start)."""
    lo, hi, best = start, end, start
    while lo <= hi:
        mid = (lo + hi) // 2
        if idx.tokens(start, mid) <= MAX_TOKENS:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best


def _coalesce(regions: list[_Region], idx: _LineIndex) -> list[_Region]:
    """Merge runs of small adjacent regions.

    A file of twenty one-line helpers should be one chunk, not twenty: tiny
    chunks retrieve badly (no context to embed) and inflate the index.
    """
    out: list[_Region] = []
    for r in regions:
        if (
            out
            and not r.atomic
            and not out[-1].atomic
            and r.start > out[-1].end
            # Definitions are separated by blank lines; absorbing them keeps
            # the merged span exact and contiguous.
            and idx.blank(out[-1].end + 1, r.start - 1)
            and idx.tokens(out[-1].start, r.end) <= COALESCE_TARGET
            and (
                idx.tokens(r.start, r.end) < COALESCE_BELOW
                or idx.tokens(out[-1].start, out[-1].end) < COALESCE_BELOW
            )
        ):
            prev = out[-1]
            prev.end = r.end
            prev.label = _merge_labels(prev.label, r.label)
            prev.symbol_index = None  # spans more than one definition now
        else:
            out.append(r)
    return out


def _merge_labels(a: str, b: str) -> str:
    names = [n for n in (a.split(", ") + b.split(", ")) if n and n != "module"]
    if not names:
        return "module"
    joined = ", ".join(dict.fromkeys(names))
    return joined if len(joined) <= 120 else joined[:117] + "..."


# -- emit ---------------------------------------------------------------------


def _emit(path: str, parsed: ParsedFile, regions: list[_Region], idx: _LineIndex) -> list[Chunk]:
    chunks: list[Chunk] = []
    for ord_, r in enumerate(regions):
        body = idx.text(r.start, r.end)
        if not body.strip():
            continue
        qual = (
            parsed.symbols[r.symbol_index].qualname if r.symbol_index is not None else ""
        )
        chunks.append(
            Chunk(
                ord=ord_,
                start_line=r.start,
                end_line=r.end,
                text=body,
                content_sha=content_sha(path, qual, body),
                n_tokens=idx.tokens(r.start, r.end),
                symbol_index=r.symbol_index,
                label=r.label or "module",
            )
        )
    return chunks


def content_sha(path: str, qualname: str, body: str) -> str:
    """Embedding cache key.

    Covers exactly what gets embedded -- path and qualname carry real semantic
    signal ("this lives in billing/webhooks/stripe.py") and are cheap. Editing
    one function therefore re-embeds that function and nothing else in the file.
    """
    h = hashlib.sha256()
    h.update(path.encode())
    h.update(b"\0")
    h.update(qualname.encode())
    h.update(b"\0")
    h.update(body.encode())
    return h.hexdigest()
