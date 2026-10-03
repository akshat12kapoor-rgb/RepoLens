"""Query preparation for the lexical channel."""

from __future__ import annotations

import re

from repolens.core.identifiers import split_identifier

_TERM = re.compile(r"[A-Za-z0-9_$]+")

# English function words only. Deliberately excludes words that look like noise
# but are load-bearing in a codebase question -- "test", "config", "error",
# "class", "type" all name real things.
STOPWORDS = frozenset("""
a an and are as at be been but by can did do does for from had has have how i
if in into is it its of on or our that the their then there these they this to
was were what when where which who why will with would you your
""".split())


def terms(raw: str) -> list[str]:
    """Query terms, with identifiers split so `parseConfig` matches `parse config`."""
    out: list[str] = []
    for token in _TERM.findall(raw):
        low = token.lower()
        if low not in STOPWORDS and len(low) > 1:
            out.append(low)
        for piece in split_identifier(token):
            p = piece.lower()
            if p != low and p not in STOPWORDS and len(p) > 1:
                out.append(p)
    return list(dict.fromkeys(out))


def fts_match(raw: str) -> str:
    """An FTS5 MATCH expression.

    Terms are OR-ed, not AND-ed: a natural-language question ANDed against code
    matches nothing. BM25 does the discrimination, rewarding documents that hit
    more of the rare terms. Every term is quoted so user input can never be
    read as FTS5 syntax.
    """
    found = terms(raw)
    return " OR ".join(f'"{t}"' for t in found)
