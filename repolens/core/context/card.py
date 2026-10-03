"""The repo card: tier 0 of the budget, present in every answer.

Small, precomputed, and always included. Without it a model reasons about
retrieved fragments with no idea what the repository *is*, which is how
confidently-wrong architectural answers happen.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_MODULES = 24
MAX_LANGS = 6
MAX_TOP_FILES = 8


@dataclass
class RepoCard:
    text: str
    n_tokens: int


def _first_sentence(text: str | None, limit: int = 180) -> str:
    if not text:
        return ""
    head = text.strip().split(". ")[0]
    return (head if head.endswith(".") else head + ".")[:limit]


def build(store, repo_id: int, root: str) -> RepoCard:
    from repolens.core.tokens import estimate_tokens

    lines: list[str] = [f"# Repository: {root.rstrip('/').rsplit('/', 1)[-1]}"]

    langs = store.language_breakdown(repo_id)
    counts = store.counts(repo_id)
    lines.append(
        f"{counts['files']} indexed files, {sum(l[2] for l in langs):,} LOC, "
        f"{counts['symbols']} symbols."
    )
    lines.append(
        "Languages: "
        + ", ".join(f"{name} ({loc:,} LOC)" for name, _, loc in langs[:MAX_LANGS] if loc)
    )

    modules = store.conn.execute(
        "SELECT m.name, m.role, m.path_prefix, m.summary, m.instability, "
        "       COUNT(mm.file_id) n "
        "FROM modules m LEFT JOIN module_members mm ON mm.module_id = m.id "
        "WHERE m.repo_id = ? GROUP BY m.id ORDER BY n DESC LIMIT ?",
        (repo_id, MAX_MODULES),
    ).fetchall()
    if modules:
        lines.append("\n## Modules")
        for m in modules:
            lines.append(
                f"- **{m['name']}** ({m['role']}, {m['n']} files, {m['path_prefix'] or '/'}) "
                f"— {_first_sentence(m['summary'])}"
            )

    top = store.conn.execute(
        "SELECT f.path, fm.fan_in FROM file_metrics fm JOIN files f ON f.id = fm.file_id "
        "WHERE f.repo_id = ? AND fm.fan_in > 0 ORDER BY fm.pagerank DESC LIMIT ?",
        (repo_id, MAX_TOP_FILES),
    ).fetchall()
    if top:
        lines.append("\n## Most depended upon")
        lines.append(
            ", ".join(f"{r['path']} ({r['fan_in']} importers)" for r in top)
        )

    text = "\n".join(lines)
    return RepoCard(text=text, n_tokens=estimate_tokens(text))
