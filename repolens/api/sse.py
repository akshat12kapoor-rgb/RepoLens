"""Server-sent event framing."""

from __future__ import annotations

import json
from typing import Any

MEDIA_TYPE = "text/event-stream"

HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    # Without this an intermediate proxy may buffer the stream, which would
    # defeat the whole point of sending evidence ahead of the prose.
    "X-Accel-Buffering": "no",
}


def event(name: str, payload: Any) -> str:
    body = json.dumps(payload, default=str)
    return f"event: {name}\ndata: {body}\n\n"


def comment(text: str) -> str:
    """A no-op frame, so an idle connection is not reaped mid-answer."""
    return f": {text}\n\n"
