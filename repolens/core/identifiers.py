"""Identifier tokenization.

Embeddings are weak at exact identifier lookup ("where is UserSession
defined"), so the lexical symbol index carries that weight. For it to match a
natural-language query, identifiers have to be split the way a person writes
them: camelCase, snake_case, SCREAMING_CASE and acronym runs all become words.
"""

from __future__ import annotations

import re

# HTTPServer -> HTTP, Server ; parseURL -> parse, URL ; foo2Bar -> foo2, Bar
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+")


def split_identifier(name: str) -> list[str]:
    parts: list[str] = []
    for piece in re.split(r"[_\-.$/\\]+", name):
        if piece:
            parts.extend(_CAMEL.findall(piece))
    return [p for p in parts if p]


def search_tokens(name: str, qualname: str = "") -> str:
    """The expanded form stored alongside a symbol for lexical matching."""
    seen: dict[str, None] = {}
    for source in (name, qualname):
        if not source:
            continue
        for tok in split_identifier(source):
            seen.setdefault(tok.lower(), None)
            seen.setdefault(tok, None)
    return " ".join(seen)
