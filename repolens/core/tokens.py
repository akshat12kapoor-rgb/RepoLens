"""Token estimation.

The budgeter needs a token count for every chunk at index time, long before a
model is chosen. Running a real BPE tokenizer over the whole repo costs more
than the rest of indexing combined, so we estimate.

The estimator is calibrated against cl100k/o200k on source code, where the
ratio sits near 3.4 chars/token -- lower than prose because identifiers,
punctuation and indentation fragment heavily. It is deliberately a slight
over-estimate: the budgeter must never promise more room than it has.
"""

from __future__ import annotations

CHARS_PER_TOKEN = 3.4


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    # Indentation tokenizes far denser than body text; count it separately so
    # deeply-nested code is not systematically under-estimated.
    newlines = text.count("\n")
    return int(len(text) / CHARS_PER_TOKEN) + newlines // 4 + 1
