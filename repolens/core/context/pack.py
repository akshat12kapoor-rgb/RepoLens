"""Tiered context packing.

  tier 0  repo card          always present, small
  tier 1  module summaries   for the modules the hits touch
  tier 2  declaration skeletons for candidate files
  tier 3  chunk bodies, best first, with whatever is left

Tiers 1 and 2 hold ceilings, not allocations: anything they do not spend flows
down to bodies. Three rules make the difference between this and a truncation:

  * breadth floor -- every one of the top files gets one span before any file
    gets a second, so an answer cites several locations rather than one verbose
    file that happened to rank first
  * span merging -- adjacent chunks from one file become a single quoted range,
    which is cheaper and easier to reason over
  * demotion -- an item that will not fit as a body is retried as a skeleton,
    then as a one-line header, and only then dropped

The invariant throughout: an item's text is exactly the source for the lines it
claims. Merging is refused across a gap precisely because the missing lines
would make the claimed range a lie.
"""

from __future__ import annotations

from dataclasses import dataclass

from repolens.core.context import evidence as E
from repolens.core.context.budget import Budget
from repolens.core.context.card import build as build_card
from repolens.core.context.skeleton import file_skeleton
from repolens.core.tokens import estimate_tokens

BREADTH_FLOOR = 5  # distinct files guaranteed a span before any file gets two
MAX_SKELETON_FILES = 12
MAX_MODULES = 6
MAX_ALL_MODULES = 30


@dataclass
class Span:
    file_id: int
    path: str
    start: int
    end: int
    text: str
    n_tokens: int
    chunk_ids: tuple[int, ...]
    score: float
    label: str


def merge_spans(hits, texts: dict[int, str]) -> list[Span]:
    """Fuse adjacent or overlapping chunks from the same file.

    Contiguity is required. Two chunks separated by even one unshown line
    cannot be presented as a single range without the text and the line numbers
    disagreeing, which is the one thing the citation contract forbids.
    """
    by_path: dict[str, list] = {}
    for hit in hits:
        by_path.setdefault(hit.path, []).append(hit)

    out: list[Span] = []
    for path, group in by_path.items():
        group.sort(key=lambda h: (h.start_line, h.end_line))
        current: Span | None = None
        for hit in group:
            text = hit.text if hit.text is not None else texts.get(hit.chunk_id, "")
            if current is not None and hit.start_line <= current.end + 1:
                lines = text.split("\n")
                offset = current.end + 1 - hit.start_line
                tail = lines[offset:] if offset < len(lines) else []
                if tail:
                    current.text += "\n" + "\n".join(tail)
                current.end = max(current.end, hit.end_line)
                current.chunk_ids += (hit.chunk_id,)
                current.score = max(current.score, hit.score)
                current.n_tokens = estimate_tokens(current.text)
                continue
            if current is not None:
                out.append(current)
            current = Span(
                file_id=getattr(hit, "file_id", 0), path=path,
                start=hit.start_line, end=hit.end_line, text=text,
                n_tokens=estimate_tokens(text), chunk_ids=(hit.chunk_id,),
                score=hit.score, label=hit.label or (hit.qualname or ""),
            )
        if current is not None:
            out.append(current)
    out.sort(key=lambda s: -s.score)
    return out


def pack(
    store,
    repo_id: int,
    root: str,
    hits,
    *,
    budget: Budget | None = None,
    include_card: bool = True,
    query: str | None = None,
    extra_items: list[E.EvidenceItem] | None = None,
    all_modules: bool = False,
) -> E.EvidenceSet:
    budget = budget or Budget.for_model()
    report = E.PackReport(budget=budget.total, considered=len(hits))
    items: list[E.EvidenceItem] = []
    used = 0

    texts = _chunk_texts(store, [h.chunk_id for h in hits if h.text is None])
    spans = merge_spans(hits, texts)
    file_ids = _file_ids(store, sorted({s.path for s in spans}))
    for span in spans:
        span.file_id = file_ids.get(span.path, 0)

    # -- tier 0: the repo card ------------------------------------------------
    if include_card:
        card = build_card(store, repo_id, root)
        ceiling = budget.ceiling("card")
        text, cost = card.text, card.n_tokens
        if cost > ceiling:
            # Tier 0 is always present: trim it to the ceiling rather than drop
            # it. Without the card the model reasons about fragments with no
            # idea what the repository is, which is how confident nonsense
            # about architecture happens.
            keep = max(1, int(len(text) * ceiling / cost))
            text = text[:keep].rsplit("\n", 1)[0] + "\n…"
            cost = estimate_tokens(text)
        items.append(E.EvidenceItem(kind=E.CARD, text=text, n_tokens=cost))
        used += cost
        report.by_tier["card"] = 1

    # -- structured facts from a planner route (e.g. an exact importer list) ---
    for item in extra_items or []:
        items.append(item)
        used += item.n_tokens
        report.by_tier[item.kind] = report.by_tier.get(item.kind, 0) + 1

    # -- tier 1: module summaries --------------------------------------------
    ceiling = used + budget.ceiling("module")
    modules = (_all_modules(store, repo_id) if all_modules else
               _modules_for(store, repo_id, [s.file_id for s in spans]))
    for name, prefix, summary in modules:
        cost = estimate_tokens(summary)
        if used + cost > ceiling:
            break
        items.append(E.EvidenceItem(kind=E.MODULE, text=summary, n_tokens=cost,
                                    label=f"{name} ({prefix or '/'})"))
        used += cost
        report.by_tier["module"] = report.by_tier.get("module", 0) + 1

    # -- tier 2: declaration skeletons ---------------------------------------
    ceiling = used + budget.ceiling("skeleton")
    skeletoned: set[str] = set()
    # A test file's skeleton is a list of test_* names -- near-zero information
    # for "how does X work", and it was consuming 9% of every context. Bodies
    # from test files are still eligible: a test can demonstrate usage. Skipped
    # only when the question is not itself about tests.
    skip_tests = query is not None and not _about_tests(query)
    test_paths = _test_paths(store, repo_id) if skip_tests else set()
    for path, fid in _ranked_files(spans)[:MAX_SKELETON_FILES]:
        if path in test_paths:
            continue
        skeleton = file_skeleton(store, fid, path)
        if skeleton is None:
            continue
        cost = estimate_tokens(skeleton.text)
        if used + cost > ceiling:
            continue
        items.append(E.EvidenceItem(
            kind=E.SKELETON, text=skeleton.text, n_tokens=cost, path=path,
            start_line=skeleton.start_line, end_line=skeleton.end_line,
        ))
        used += cost
        skeletoned.add(path)
        report.by_tier["skeleton"] = report.by_tier.get("skeleton", 0) + 1

    # -- tier 3: bodies -------------------------------------------------------
    used = _pack_bodies(store, spans, items, used, budget, report, skeletoned)

    report.used = used
    report.packed = len(items)
    return E.EvidenceSet(items=items, report=report)


def _pack_bodies(store, spans, items, used, budget, report, skeletoned) -> int:
    remaining = budget.total - used
    if remaining <= 0 or not spans:
        report.dropped += len(spans)
        return used

    seen_files: set[str] = set()
    first_pass: list[Span] = []
    rest: list[Span] = []
    for span in spans:
        if span.path not in seen_files and len(seen_files) < BREADTH_FLOOR:
            seen_files.add(span.path)
            first_pass.append(span)
        else:
            rest.append(span)

    # Value density, not raw score: a 1,200-token span must earn its place
    # against four 300-token spans that together score higher.
    rest.sort(key=lambda s: -(s.score / max(s.n_tokens, 1)))

    for span in first_pass + rest:
        if used + span.n_tokens <= budget.total:
            items.append(E.EvidenceItem(
                kind=E.BODY, text=span.text, n_tokens=span.n_tokens,
                path=span.path, start_line=span.start, end_line=span.end,
                chunk_ids=span.chunk_ids, score=span.score, label=span.label,
            ))
            used += span.n_tokens
            report.by_tier["body"] = report.by_tier.get("body", 0) + 1
            continue

        if span.path not in skeletoned:
            skeleton = file_skeleton(store, span.file_id, span.path)
            if skeleton is not None:
                cost = estimate_tokens(skeleton.text)
                if used + cost <= budget.total:
                    items.append(E.EvidenceItem(
                        kind=E.SKELETON, text=skeleton.text, n_tokens=cost,
                        path=span.path, start_line=skeleton.start_line,
                        end_line=skeleton.end_line, score=span.score,
                    ))
                    used += cost
                    skeletoned.add(span.path)
                    report.demoted += 1
                    report.by_tier["skeleton"] = report.by_tier.get("skeleton", 0) + 1
                    continue

        header = f"{span.label or 'code'} at {span.path}:{span.start}-{span.end}"
        cost = estimate_tokens(header)
        if used + cost <= budget.total:
            items.append(E.EvidenceItem(
                kind=E.HEADER, text=header, n_tokens=cost, path=span.path,
                start_line=span.start, end_line=span.end, score=span.score,
                label=span.label,
            ))
            used += cost
            report.demoted += 1
            report.by_tier["header"] = report.by_tier.get("header", 0) + 1
        else:
            report.dropped += 1
    return used


# -- lookups ------------------------------------------------------------------


def _about_tests(query: str) -> bool:
    from repolens.core.retrieve.search import _query_is_about_tests

    return _query_is_about_tests(query)


def _test_paths(store, repo_id: int) -> set[str]:
    return {
        r[0]
        for r in store.conn.execute(
            "SELECT path FROM files WHERE repo_id = ? AND is_test = 1", (repo_id,)
        )
    }


def _chunk_texts(store, chunk_ids: list[int]) -> dict[int, str]:
    if not chunk_ids:
        return {}
    rows = store.conn.execute(
        "SELECT id, text FROM chunks WHERE id IN (%s)" % ",".join("?" * len(chunk_ids)),
        chunk_ids,
    )
    return {int(r[0]): r[1] for r in rows}


def _file_ids(store, paths: list[str]) -> dict[str, int]:
    if not paths:
        return {}
    rows = store.conn.execute(
        "SELECT id, path FROM files WHERE path IN (%s)" % ",".join("?" * len(paths)),
        paths,
    )
    return {r[1]: int(r[0]) for r in rows}


def _ranked_files(spans) -> list[tuple[str, int]]:
    best: dict[str, tuple[float, int]] = {}
    for span in spans:
        prev = best.get(span.path)
        if prev is None or span.score > prev[0]:
            best[span.path] = (span.score, span.file_id)
    return [
        (path, fid)
        for path, (_, fid) in sorted(best.items(), key=lambda kv: -kv[1][0])
    ]


def _all_modules(store, repo_id: int):
    rows = store.conn.execute(
        "SELECT name, path_prefix, summary FROM modules WHERE repo_id = ? "
        "AND summary != '' ORDER BY fan_in DESC, name LIMIT ?",
        (repo_id, MAX_ALL_MODULES),
    ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


def _modules_for(store, repo_id: int, file_ids: list[int]):
    ids = [f for f in dict.fromkeys(file_ids) if f]
    if not ids:
        return []
    rows = store.conn.execute(
        "SELECT DISTINCT m.name, m.path_prefix, m.summary FROM modules m "
        "JOIN module_members mm ON mm.module_id = m.id "
        "WHERE m.repo_id = ? AND mm.file_id IN (%s) AND m.summary != '' "
        "LIMIT ?" % ",".join("?" * len(ids)),
        [repo_id, *ids, MAX_MODULES],
    ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]
