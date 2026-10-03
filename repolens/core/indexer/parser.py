"""Parse dispatch.

A grammar crash or a pathological file must never abort an index run, so
failures degrade to an unparsed `ParsedFile` -- the chunker then windows it and
the content stays lexically searchable.
"""

from __future__ import annotations

from repolens.core.types import ParsedFile
from repolens.langs.registry import for_path


def parse_source(path: str, text: str) -> ParsedFile:
    lang = for_path(path)
    if lang is None:
        return ParsedFile(lang="other", symbols=[], imports=[], ok=False)
    try:
        return lang.parse(text.encode("utf-8", "replace"))
    except Exception:
        return ParsedFile(lang=getattr(lang, "name", "other"), symbols=[],
                          imports=[], ok=False)


def is_test_file(path: str) -> bool:
    lang = for_path(path)
    return bool(lang and lang.is_test_file(path))
