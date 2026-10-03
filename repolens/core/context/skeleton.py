"""Declaration skeletons: a file with its bodies elided.

This is the highest-leverage tier in the budget. Most architectural questions
are answered by declarations -- what exists, what it is called, what it takes
and returns -- not by statement bodies. A 400-line file renders to 40 lines,
so ten files fit in the window where two full bodies would have.

Skeletons are built from the stored symbol table rather than re-read from disk.
That keeps them consistent with whatever was indexed (the working tree may have
moved on) and means a skeleton costs one query, no parsing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

ELISION = "..."
MAX_DOC_CHARS = 160
DEFAULT_MAX_SYMBOLS = 80


@dataclass
class Skeleton:
    path: str
    text: str
    start_line: int
    end_line: int
    n_symbols: int
    truncated: bool = False
    lines: list[tuple[int, str]] = field(default_factory=list)  # (source line, text)


def _render_signature(signature: str, kind: str, name: str) -> list[str]:
    """Split a leading decorator run onto its own lines.

    Signatures are stored whitespace-collapsed, so `@classmethod def open(...)`
    arrives as one string; a reader expects the decorator above the def.
    """
    sig = (signature or f"{kind} {name}").strip()
    if not sig.startswith("@"):
        return [sig]
    parts: list[str] = []
    rest = sig
    while rest.startswith("@"):
        cut = len(rest)
        for marker in (" def ", " class ", " async def "):
            found = rest.find(marker)
            if found != -1:
                cut = min(cut, found)
        parts.append(rest[:cut].strip())
        rest = rest[cut:].strip()
        if not rest:
            break
    if rest:
        parts.append(rest)
    return parts


def file_skeleton(
    store, file_id: int, path: str, *, max_symbols: int = DEFAULT_MAX_SYMBOLS
) -> Skeleton | None:
    rows = store.conn.execute(
        "SELECT id, parent_id, kind, name, signature, docstring, start_line, end_line "
        "FROM symbols WHERE file_id = ? ORDER BY ord",
        (file_id,),
    ).fetchall()
    if not rows:
        return None

    depth: dict[int, int] = {}
    out: list[tuple[int, str]] = []
    truncated = len(rows) > max_symbols
    kept = rows[:max_symbols]

    for row in kept:
        parent = row["parent_id"]
        level = depth[parent] + 1 if parent in depth else 0
        depth[row["id"]] = level
        pad = "    " * level

        for line in _render_signature(row["signature"], row["kind"], row["name"]):
            out.append((int(row["start_line"]), pad + line))

        doc = (row["docstring"] or "").strip()
        if doc:
            first = doc.split("\n", 1)[0][:MAX_DOC_CHARS]
            out.append((int(row["start_line"]), f'{pad}    """{first}"""'))

        has_children = any(r["parent_id"] == row["id"] for r in kept)
        if not has_children:
            out.append((int(row["end_line"]), f"{pad}    {ELISION}"))

    if truncated:
        last = int(kept[-1]["end_line"])
        out.append((last, f"{ELISION} {len(rows) - max_symbols} more declarations"))

    return Skeleton(
        path=path,
        text="\n".join(text for _, text in out),
        start_line=int(rows[0]["start_line"]),
        end_line=int(kept[-1]["end_line"]),
        n_symbols=len(kept),
        truncated=truncated,
        lines=out,
    )
