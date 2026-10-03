"""Module summaries.

Two summarizers behind one interface. The heuristic one is always available and
uses only what the index already knows; the LLM one produces better prose when a
key is present. Naming is the least load-bearing part of the map -- the
structure, centrality and coupling are computed either way -- so the heuristic
is the default rather than a degraded mode.

Summaries are cached against `modules.members_sha`, so re-analysing a repo where
one module changed re-summarises one module.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

MAX_SKELETON_FILES = 8
MAX_SYMBOLS_PER_FILE = 12


def collect_context(store, module, path_of: dict[int, str]) -> dict:
    """What either summarizer gets to look at: the module's most central files
    as declaration skeletons, plus any README sitting in its directory."""
    top = module.top_members(MAX_SKELETON_FILES)
    skeletons = []
    for fid in top:
        rows = store.conn.execute(
            "SELECT kind, name, signature, docstring FROM symbols "
            "WHERE file_id = ? AND parent_id IS NULL ORDER BY ord LIMIT ?",
            (fid, MAX_SYMBOLS_PER_FILE),
        ).fetchall()
        skeletons.append(
            {
                "path": path_of.get(fid, ""),
                "symbols": [
                    {"kind": r["kind"], "name": r["name"],
                     "signature": (r["signature"] or "")[:160],
                     "doc": (r["docstring"] or "").split("\n")[0][:160]}
                    for r in rows
                ],
            }
        )
    readme = store.conn.execute(
        "SELECT c.text FROM chunks c JOIN files f ON f.id = c.file_id "
        "WHERE f.path LIKE ? AND lower(f.path) LIKE '%readme%' "
        "ORDER BY c.ord LIMIT 1",
        (f"{module.path_prefix}/%" if module.path_prefix else "%",),
    ).fetchone()
    return {
        "name": module.name,
        "path_prefix": module.path_prefix,
        "role": module.role,
        "files": len(module.members),
        "instability": round(module.instability, 2),
        "fan_in": module.fan_in,
        "fan_out": module.fan_out,
        "skeletons": skeletons,
        "readme": (readme[0][:800] if readme else None),
    }


ROLE_PHRASE = {
    "util": "Depended on widely and depends on little",
    "entrypoint": "Drives other modules and is depended on by almost nothing",
    "core": "Sits in the middle of the dependency graph",
    "test": "Exercises other modules",
}


class HeuristicSummarizer:
    """Assembles a description from indexed facts. No prose invention.

    Every clause is something the index measured, so the summary can be trusted
    literally -- which matters more here than fluency.
    """

    model_id = "heuristic-v1"

    def summarize(self, context: dict) -> str:
        parts: list[str] = []
        where = context["path_prefix"] or "the repository root"
        parts.append(f"{context['files']} files under {where}.")

        names: list[str] = []
        for skel in context["skeletons"][:4]:
            leaf = skel["path"].rsplit("/", 1)[-1]
            exported = [s["name"] for s in skel["symbols"]
                        if not s["name"].startswith("_")][:3]
            names.append(f"{leaf} ({', '.join(exported)})" if exported else leaf)
        if names:
            parts.append("Most central: " + "; ".join(names) + ".")

        doc = next(
            (s["doc"] for skel in context["skeletons"] for s in skel["symbols"] if s["doc"]),
            None,
        )
        if doc:
            parts.append(f'Representative: "{doc.rstrip(".")}."')

        parts.append(
            f"{ROLE_PHRASE.get(context['role'], 'Role unclear')} "
            f"(instability {context['instability']}, "
            f"{context['fan_in']} in / {context['fan_out']} out)."
        )
        return " ".join(parts)


ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
PROMPT = """You are documenting an unfamiliar codebase for a new engineer.

Given one module's most central files as declaration skeletons, write:
1. A short module name (2-4 words, title case).
2. One paragraph, at most three sentences, saying what the module is FOR.

Describe only what the skeletons support. Do not speculate about behaviour that
is not visible, and do not restate the file list.

Reply as JSON: {"name": "...", "summary": "..."}

Module: %s
Directory: %s
Files: %d, instability %.2f

%s"""


class AnthropicSummarizer:
    """LLM summaries via the Messages API.

    NOTE: unexercised without an API key -- the code path has never run against
    the live endpoint in this repo's history. Treat as unverified until it has.
    """

    def __init__(self, model: str = "claude-sonnet-5", api_key: str | None = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.model_id = f"anthropic/{model}"
        self._model = model
        self._fallback = HeuristicSummarizer()

    def summarize(self, context: dict) -> str:
        skeletons = "\n\n".join(
            f"# {s['path']}\n"
            + "\n".join(f"{sym['kind']} {sym['signature'] or sym['name']}"
                        for sym in s["symbols"])
            for s in context["skeletons"]
        )
        prompt = PROMPT % (
            context["name"], context["path_prefix"] or "/", context["files"],
            context["instability"], skeletons[:12000],
        )
        payload = json.dumps({
            "model": self._model,
            "max_tokens": 400,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            ANTHROPIC_URL, data=payload,
            headers={"x-api-key": self.api_key,
                     "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read())
            text = "".join(b.get("text", "") for b in body.get("content", []))
            parsed = json.loads(text[text.index("{") : text.rindex("}") + 1])
            return str(parsed["summary"]).strip()
        except (urllib.error.URLError, KeyError, ValueError, json.JSONDecodeError):
            # A summary is a convenience; never fail an analysis run over one.
            return self._fallback.summarize(context)


def get_summarizer(name: str = "auto"):
    if name in ("auto", "anthropic"):
        try:
            return AnthropicSummarizer()
        except Exception:
            if name == "anthropic":
                raise
    return HeuristicSummarizer()
