"""Execute a plan: the retrieval routes that do not go through similarity search.

Each route returns extra `Hit`s to pack alongside ordinary retrieval, plus
optional evidence items that carry structured facts (an exact importer list).
Everything quoted is still a real source span -- the citation contract does not
change because the route did.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from repolens.core.context import evidence as E
from repolens.core.retrieve.plan import Intent, Plan
from repolens.core.retrieve.search import Hit
from repolens.core.tokens import estimate_tokens

MAX_LISTED = 40  # entries per direction shown in the graph item
MAX_MODULE_FILES = 6
MAX_ARCH_FILES = 8
DEFAULT_SCORE = 0.05  # roughly the top of the RRF scale, used when nothing else sets it


@dataclass
class Routed:
    hits: list[Hit] = field(default_factory=list)
    items: list[E.EvidenceItem] = field(default_factory=list)
    all_modules: bool = False
    skeleton_share: float | None = None
    module_share: float | None = None


def apply(store, repo_id: int, plan: Plan, *, base_score: float = DEFAULT_SCORE) -> Routed:
    if plan.intent == Intent.TRACE_DEPENDENCY and plan.targets:
        return trace(store, repo_id, plan, base_score)
    if plan.intent == Intent.EXPLAIN_MODULE:
        return explain_module(store, repo_id, plan, base_score)
    if plan.intent == Intent.ARCHITECTURE:
        return architecture(store, repo_id, base_score)
    return Routed()


# -- helpers ------------------------------------------------------------------


def _file_id(conn, repo_id: int, path: str) -> int | None:
    row = conn.execute("SELECT id FROM files WHERE repo_id = ? AND path = ?",
                       (repo_id, path)).fetchone()
    return int(row[0]) if row else None


def line_hit(conn, file_id: int, path: str, line: int, score: float,
             label: str = "") -> Hit | None:
    """A one-statement span, sliced out of the chunk that contains it.

    Slicing the stored chunk text (rather than re-reading the file) keeps the
    invariant that quoted text is exactly what was indexed. A parenthesised
    import that continues over several lines is extended to its closing paren,
    so the quote is a whole statement.
    """
    row = conn.execute(
        "SELECT id, start_line, end_line, text FROM chunks WHERE file_id = ? "
        "AND start_line <= ? AND end_line >= ? ORDER BY end_line - start_line LIMIT 1",
        (file_id, line, line)).fetchone()
    if row is None:
        return None
    lines = row["text"].split("\n")
    first = line - row["start_line"]
    last = first
    if "(" in lines[first] and ")" not in lines[first]:
        for i in range(first + 1, min(len(lines), first + 30)):
            last = i
            if ")" in lines[i]:
                break
    text = "\n".join(lines[first:last + 1])
    return Hit(chunk_id=int(row["id"]), path=path, start_line=line,
               end_line=row["start_line"] + last, label=label, qualname=None,
               n_tokens=estimate_tokens(text), score=score, text=text)


def first_chunk_hit(conn, file_id: int, path: str, score: float) -> Hit | None:
    row = conn.execute(
        "SELECT c.id, c.start_line, c.end_line, c.label, c.n_tokens, c.text "
        "FROM chunks c WHERE c.file_id = ? ORDER BY c.start_line LIMIT 1",
        (file_id,)).fetchone()
    if row is None:
        return None
    return Hit(chunk_id=int(row["id"]), path=path, start_line=row["start_line"],
               end_line=row["end_line"], label=row["label"] or "", qualname=None,
               n_tokens=row["n_tokens"], score=score, text=row["text"])


# -- trace_dependency ---------------------------------------------------------


def trace(store, repo_id: int, plan: Plan, base_score: float) -> Routed:
    conn = store.conn
    routed = Routed(skeleton_share=0.10)
    sections: list[str] = []
    score = base_score * 1.2

    for path in plan.targets[:2]:
        fid = _file_id(conn, repo_id, path)
        if fid is None:
            continue
        lines = [f"Resolved import edges for {path} (exact, from the import graph "
                 f"-- not a similarity search)."]

        if plan.direction in ("importers", "both"):
            rows = conn.execute(
                "SELECT f.path, e.line, e.module FROM edges e JOIN files f ON f.id = e.src_file "
                "WHERE e.dst_file = ? AND e.kind = 'depends' AND e.src_file != ? "
                "ORDER BY f.is_test, f.path, e.line", (fid, fid)).fetchall()
            files = list(dict.fromkeys(r["path"] for r in rows))
            lines.append(f"imported by {len(files)} file(s):")
            seen_files: set[str] = set()
            shown = 0
            for r in rows:
                if r["path"] in seen_files:
                    continue
                if shown >= MAX_LISTED:
                    break
                seen_files.add(r["path"])
                shown += 1
                lines.append(f"  {r['path']}:{r['line']}" if r["line"] else f"  {r['path']}")
                src_id = _file_id(conn, repo_id, r["path"])
                if src_id and r["line"]:
                    hit = line_hit(conn, src_id, r["path"], r["line"], score,
                                   label=f"imports {path}")
                    if hit:
                        routed.hits.append(hit)
            if len(files) > shown:
                lines.append(f"  … and {len(files) - shown} more not shown")

        if plan.direction in ("imports", "both"):
            rows = conn.execute(
                "SELECT f.path, e.line FROM edges e JOIN files f ON f.id = e.dst_file "
                "WHERE e.src_file = ? AND e.kind = 'depends' AND e.dst_file != ? "
                "ORDER BY f.path, e.line", (fid, fid)).fetchall()
            files = list(dict.fromkeys(r["path"] for r in rows))
            lines.append(f"imports {len(files)} in-repo file(s):")
            shown_paths: set[str] = set()
            for r in rows:
                if r["path"] in shown_paths or len(shown_paths) >= MAX_LISTED:
                    continue
                shown_paths.add(r["path"])
                lines.append(f"  {r['path']} (imported at {path}:{r['line']})"
                             if r["line"] else f"  {r['path']}")
                if r["line"]:
                    hit = line_hit(conn, fid, path, r["line"], score,
                                   label=f"imports {r['path']}")
                    if hit:
                        routed.hits.append(hit)
            if len(files) > len(shown_paths):
                lines.append(f"  … and {len(files) - len(shown_paths)} more not shown")
            ext = [r[0] for r in conn.execute(
                "SELECT DISTINCT dst_external FROM edges WHERE src_file = ? AND "
                "kind = 'depends' AND dst_external IS NOT NULL ORDER BY 1 LIMIT 15", (fid,))]
            if ext:
                lines.append("external packages: " + ", ".join(ext))

        sections.append("\n".join(lines))
        seed = first_chunk_hit(conn, fid, path, score)
        if seed:
            routed.hits.append(seed)

    if sections:
        text = "\n\n".join(sections)
        routed.items.append(E.EvidenceItem(
            kind=E.GRAPH, text=text, n_tokens=estimate_tokens(text),
            label=", ".join(plan.targets[:2])))
    return routed


def _is_test_path(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return "/tests/" in f"/{path}" or "/test/" in f"/{path}" or name.startswith("test_") \
        or name.endswith(("_test.py", "_test.go", ".test.ts", ".spec.ts"))


# -- explain_module -----------------------------------------------------------


def explain_module(store, repo_id: int, plan: Plan, base_score: float) -> Routed:
    conn = store.conn
    module_id = None
    if plan.targets:
        fid = _file_id(conn, repo_id, plan.targets[0])
        row = conn.execute("SELECT module_id FROM module_members WHERE file_id = ?",
                           (fid,)).fetchone() if fid else None
        module_id = row[0] if row else None
    if module_id is None and plan.mention:
        mention = plan.mention.strip("/").lower()
        row = conn.execute(
            "SELECT id FROM modules WHERE repo_id = ? AND (lower(name) = ? "
            "OR lower(path_prefix) = ? OR lower(path_prefix) LIKE ?) LIMIT 1",
            (repo_id, mention, mention, f"%/{mention}")).fetchone()
        module_id = row[0] if row else None
    if module_id is None:
        return Routed()

    rows = conn.execute(
        "SELECT f.id, f.path FROM module_members mm JOIN files f ON f.id = mm.file_id "
        "WHERE mm.module_id = ? AND f.is_test = 0 ORDER BY mm.centrality DESC LIMIT ?",
        (module_id, MAX_MODULE_FILES)).fetchall()
    routed = Routed(module_share=0.15)
    for r in rows:
        hit = first_chunk_hit(conn, r["id"], r["path"], base_score * 1.1)
        if hit:
            routed.hits.append(hit)
    return routed


# -- architecture -------------------------------------------------------------


def architecture(store, repo_id: int, base_score: float) -> Routed:
    """The whole-repo view: every module summary and the most central files.

    Similarity search is the wrong tool for "how is this organised" -- the
    answer is spread across the tree, and nothing in it matches the question's
    words.
    """
    conn = store.conn
    rows = conn.execute(
        "SELECT f.id, f.path FROM file_metrics m JOIN files f ON f.id = m.file_id "
        "WHERE f.repo_id = ? AND f.is_test = 0 ORDER BY m.pagerank DESC LIMIT ?",
        (repo_id, MAX_ARCH_FILES)).fetchall()
    routed = Routed(all_modules=True, module_share=0.25)
    for r in rows:
        hit = first_chunk_hit(conn, r["id"], r["path"], base_score)
        if hit:
            routed.hits.append(hit)
    return routed


def describe(plan: Plan) -> str:
    return json.dumps({"intent": plan.intent.value, "targets": plan.targets,
                       "direction": plan.direction, "note": plan.note})
