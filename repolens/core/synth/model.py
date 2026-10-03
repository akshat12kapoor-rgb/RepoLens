"""Language model providers for answer synthesis."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Protocol, runtime_checkable


@runtime_checkable
class LanguageModel(Protocol):
    model_id: str
    context_window: int

    def complete(self, system: str, user: str, max_tokens: int) -> str: ...


ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
MAX_RETRIES = 4


class AnthropicModel:
    """Claude via the Messages API.

    NOTE: unverified. This code path has never run against the live endpoint in
    this repo's history, because no API key has been available. The request
    shape follows the documented API, but treat it as untested until it has
    actually answered a question.
    """

    def __init__(self, model: str = "claude-sonnet-5-5", api_key: str | None = None,
                 context_window: int = 200_000):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.model_id = f"anthropic/{model}"
        self._model = model
        self.context_window = context_window

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> str:
        payload = json.dumps({
            "model": self._model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }).encode()
        req = urllib.request.Request(
            ANTHROPIC_URL, data=payload,
            headers={"x-api-key": self.api_key,
                     "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
        )
        for attempt in range(MAX_RETRIES):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    body = json.loads(resp.read())
                return "".join(b.get("text", "") for b in body.get("content", []))
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2**attempt)
            except urllib.error.URLError:
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2**attempt)
        return ""


_HEADING = re.compile(r"^### \[([^\]]+)\]", re.M)


class EchoModel:
    """A deterministic stand-in that cites what it was actually given.

    Not a toy: it makes the whole `ask` pipeline -- packing, rendering,
    citation parsing, validation, repair -- runnable and testable with no key
    and no network. Everything except the prose is exercised for real.
    """

    model_id = "echo-v1"
    context_window = 200_000

    def __init__(self, max_citations: int = 4):
        self.max_citations = max_citations

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> str:
        citations = _HEADING.findall(user)[: self.max_citations]
        if not citations:
            return "No relevant code was retrieved for this question."
        lines = [
            "Based on the retrieved context, the relevant code is in "
            f"{len(citations)} location(s)."
        ]
        for citation in citations:
            lines.append(f"- Relevant code appears at [{citation}].")
        return "\n".join(lines)


def get_model(name: str = "auto") -> LanguageModel:
    if name in ("auto", "anthropic"):
        try:
            return AnthropicModel()
        except Exception:
            if name == "anthropic":
                raise
    return EchoModel()
