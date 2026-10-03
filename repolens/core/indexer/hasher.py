"""Read, hash and classify one file.

The sha256 is the incrementality key for the whole system: everything
downstream (symbols, chunks, embeddings, module summaries) is invalidated by
a change to it and by nothing else.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from repolens.core.indexer.walker import looks_generated
from repolens.core.types import WalkedFile


@dataclass(slots=True)
class LoadedFile:
    file: WalkedFile
    sha256: str
    text: str
    loc: int
    is_generated: bool


def load(wf: WalkedFile) -> LoadedFile | None:
    """Returns None for binary or undecodable files."""
    try:
        with open(wf.abspath, "rb") as fh:
            data = fh.read()
    except OSError:
        return None

    if b"\x00" in data[:8192]:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = data.decode("utf-8", "replace")
        except Exception:
            return None

    return LoadedFile(
        file=wf,
        sha256=hashlib.sha256(data).hexdigest(),
        text=text,
        loc=text.count("\n") + (1 if text and not text.endswith("\n") else 0),
        is_generated=looks_generated(wf.path, text),
    )
