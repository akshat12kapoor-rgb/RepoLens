"""Skeletons, the repo card, and the tiered packer.

The invariant under everything here: an item's text is exactly the source for
the lines it claims. If that breaks, every citation downstream becomes a lie
that looks like evidence.
"""

from __future__ import annotations

import pytest

from repolens.core.context.budget import Budget
from repolens.core.context.card import build as build_card
from repolens.core.context.evidence import BODY, CARD, SKELETON, EvidenceItem, EvidenceSet
from repolens.core.context.pack import merge_spans, pack
from repolens.core.context.skeleton import file_skeleton
from repolens.core.retrieve.search import Hit


@pytest.fixture
def indexed(repo, store, index):
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/service.py", '''
        import os


        class Service:
            """Coordinates the work."""

            def start(self, port: int) -> bool:
                """Begin listening."""
                for i in range(10):
                    print(i)
                return True

            def stop(self) -> None:
                print("stopping")


        def helper(value):
            """Tiny helper."""
            return value * 2
    ''')
    repo.write("pkg/other.py", "from .service import Service\n\ndef go():\n    return 1\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))
    fid = store.conn.execute(
        "SELECT id FROM files WHERE path = 'pkg/service.py'"
    ).fetchone()[0]
    return store, repo_id, fid


def hit(path, start, end, text, score=1.0, chunk_id=1, label=""):
    return Hit(chunk_id=chunk_id, path=path, start_line=start, end_line=end,
               label=label, qualname=None, n_tokens=10, score=score, text=text)


# -- skeletons ----------------------------------------------------------------


def test_skeleton_keeps_declarations_and_elides_bodies(indexed):
    store, _, fid = indexed
    sk = file_skeleton(store, fid, "pkg/service.py")
    assert "class Service:" in sk.text
    assert "def start(self, port: int) -> bool:" in sk.text
    assert '"""Begin listening."""' in sk.text
    assert "..." in sk.text
    # The body is gone; that is the whole point.
    assert "for i in range(10)" not in sk.text
    assert "print(i)" not in sk.text


def test_skeleton_is_much_smaller_than_the_bodies(indexed):
    store, _, fid = indexed
    from repolens.core.tokens import estimate_tokens

    sk = file_skeleton(store, fid, "pkg/service.py")
    bodies = store.conn.execute(
        "SELECT SUM(n_tokens) FROM chunks WHERE file_id = ?", (fid,)
    ).fetchone()[0]
    assert estimate_tokens(sk.text) < bodies


def test_skeleton_nests_methods_under_their_class(indexed):
    store, _, fid = indexed
    sk = file_skeleton(store, fid, "pkg/service.py")
    lines = sk.text.split("\n")
    cls = next(i for i, l in enumerate(lines) if l.startswith("class Service"))
    method = next(i for i, l in enumerate(lines) if "def start" in l)
    assert method > cls
    assert lines[method].startswith("    "), "methods are indented under the class"


def test_skeleton_splits_a_decorator_onto_its_own_line(repo, store, index):
    repo.write("m.py", '''
        class A:
            @classmethod
            def make(cls) -> "A":
                return cls()
    ''')
    index()
    fid = store.conn.execute("SELECT id FROM files WHERE path='m.py'").fetchone()[0]
    sk = file_skeleton(store, fid, "m.py")
    lines = [l.strip() for l in sk.text.split("\n")]
    assert "@classmethod" in lines
    assert any(l.startswith("def make") for l in lines)


def test_skeleton_of_a_file_without_symbols_is_none(repo, store, index):
    repo.write("notes.md", "# Title\n\nProse.\n")
    index()
    fid = store.conn.execute("SELECT id FROM files WHERE path='notes.md'").fetchone()[0]
    assert file_skeleton(store, fid, "notes.md") is None


# -- span merging -------------------------------------------------------------


def test_contiguous_chunks_merge_into_one_span():
    spans = merge_spans(
        [hit("a.py", 1, 3, "one\ntwo\nthree", chunk_id=1),
         hit("a.py", 4, 5, "four\nfive", chunk_id=2)],
        {},
    )
    assert len(spans) == 1
    assert (spans[0].start, spans[0].end) == (1, 5)
    assert spans[0].text == "one\ntwo\nthree\nfour\nfive"
    assert spans[0].chunk_ids == (1, 2)


def test_overlapping_chunks_merge_without_duplicating_lines():
    spans = merge_spans(
        [hit("a.py", 1, 4, "one\ntwo\nthree\nfour", chunk_id=1),
         hit("a.py", 3, 6, "three\nfour\nfive\nsix", chunk_id=2)],
        {},
    )
    assert len(spans) == 1
    assert (spans[0].start, spans[0].end) == (1, 6)
    assert spans[0].text.split("\n") == ["one", "two", "three", "four", "five", "six"]


def test_chunks_separated_by_a_gap_are_never_merged():
    """The citation invariant: merging 1-3 with 8-9 would claim lines 4-7 that
    were never shown, so the text and the range would disagree."""
    spans = merge_spans(
        [hit("a.py", 1, 3, "one\ntwo\nthree", chunk_id=1),
         hit("a.py", 8, 9, "eight\nnine", chunk_id=2)],
        {},
    )
    assert len(spans) == 2
    assert [(s.start, s.end) for s in spans] == [(1, 3), (8, 9)]


def test_spans_from_different_files_stay_separate():
    spans = merge_spans(
        [hit("a.py", 1, 2, "x\ny", chunk_id=1), hit("b.py", 3, 4, "z\nw", chunk_id=2)],
        {},
    )
    assert len(spans) == 2


# -- packing ------------------------------------------------------------------


def test_packed_bodies_match_the_source_lines_they_claim(indexed):
    store, repo_id, _ = indexed
    hits = [
        Hit(chunk_id=int(r["id"]), path=r["path"], start_line=r["start_line"],
            end_line=r["end_line"], label=r["label"] or "", qualname=None,
            n_tokens=r["n_tokens"], score=1.0, text=r["text"])
        for r in store.conn.execute(
            "SELECT c.*, f.path FROM chunks c JOIN files f ON f.id = c.file_id"
        )
    ]
    evidence = pack(store, repo_id, "/repo", hits, budget=Budget(total=50_000))
    for item in evidence.items:
        if item.kind != BODY:
            continue
        expected = item.end_line - item.start_line + 1
        assert len(item.text.split("\n")) == expected, item.citation


def test_nothing_packed_exceeds_the_budget(indexed):
    store, repo_id, _ = indexed
    hits = [hit("pkg/service.py", 1, 5, "x\n" * 5, score=1.0, chunk_id=i)
            for i in range(1, 4)]
    for total in (400, 1_000, 5_000):
        evidence = pack(store, repo_id, "/repo", hits, budget=Budget(total=total))
        assert evidence.report.used <= total, f"overflowed at budget {total}"


def test_the_repo_card_is_always_present_even_on_a_tiny_budget(indexed):
    store, repo_id, _ = indexed
    evidence = pack(store, repo_id, "/repo", [], budget=Budget(total=300))
    kinds = [i.kind for i in evidence.items]
    assert CARD in kinds, "tier 0 is trimmed to its ceiling, never dropped"


def test_breadth_floor_spreads_evidence_across_files(indexed):
    store, repo_id, _ = indexed
    # One verbose file scoring highest, plus several smaller ones.
    hits = [hit("big.py", i * 10, i * 10 + 9, "line\n" * 10, score=0.9, chunk_id=i)
            for i in range(1, 8)]
    hits += [hit(f"small{j}.py", 1, 2, "a\nb", score=0.5, chunk_id=100 + j)
             for j in range(4)]
    evidence = pack(store, repo_id, "/repo", hits, budget=Budget(total=3_000))
    body_paths = [i.path for i in evidence.items if i.kind == BODY]
    assert len(set(body_paths)) >= 4, "one verbose file must not eat the window"


def test_items_demote_before_they_are_dropped(indexed):
    store, repo_id, _ = indexed
    # Gaps between ranges keep these as separate spans; contiguous ones would
    # (correctly) merge into a single body and never exercise demotion.
    hits = [hit(f"wide{i}.py", i * 10, i * 10 + 1, "x" * 600 + "\ny",
                score=1.0 - i / 100, chunk_id=i) for i in range(1, 30)]
    evidence = pack(store, repo_id, "/repo", hits, budget=Budget(total=1_500))
    assert evidence.report.demoted > 0, evidence.report
    assert evidence.report.used <= 1_500
    kinds = {i.kind for i in evidence.items}
    assert "header" in kinds, "oversized bodies fall back to a one-line header"


def test_many_contiguous_chunks_collapse_to_one_span(indexed):
    store, repo_id, _ = indexed
    hits = [hit("pkg/service.py", i, i + 1, f"line{i}\nline{i + 1}", score=1.0,
                chunk_id=i) for i in range(1, 30)]
    evidence = pack(store, repo_id, "/repo", hits, budget=Budget(total=50_000))
    bodies = [i for i in evidence.items if i.kind == BODY]
    assert len(bodies) == 1, "overlapping ranges from one file are one quoted span"


def test_tier_ceilings_are_respected(indexed):
    store, repo_id, _ = indexed
    hits = [hit("pkg/service.py", 1, 2, "a\nb", score=1.0, chunk_id=1)]
    budget = Budget(total=20_000)
    evidence = pack(store, repo_id, "/repo", hits, budget=budget)
    skeleton_tokens = sum(i.n_tokens for i in evidence.items if i.kind == SKELETON)
    assert skeleton_tokens <= budget.ceiling("skeleton")


def test_test_file_skeletons_are_skipped_for_implementation_questions(repo, store, index):
    """A skeleton of test_* names answers nothing about how the code works,
    and it was consuming 9% of every context window."""
    repo.write("pkg/__init__.py", "")
    repo.write("pkg/core.py", "def go():\n    return 1\n")
    repo.write("tests/test_core.py", "\n".join(
        f"def test_case_{i}():\n    assert True\n" for i in range(40)
    ))
    index()
    repo_id = store.upsert_repo(str(repo.root))
    rows = list(store.conn.execute(
        "SELECT c.id, c.start_line, c.end_line, c.text, f.path FROM chunks c "
        "JOIN files f ON f.id = c.file_id"
    ))
    hits = [hit(r["path"], r["start_line"], r["end_line"], r["text"],
                score=1.0, chunk_id=int(r["id"])) for r in rows]

    impl = pack(store, repo_id, "/repo", hits, budget=Budget(total=20_000),
                query="how does go work")
    skeletons = {i.path for i in impl.items if i.kind == SKELETON}
    assert "tests/test_core.py" not in skeletons
    assert "pkg/core.py" in skeletons

    # ...but a question about tests still gets them.
    about = pack(store, repo_id, "/repo", hits, budget=Budget(total=20_000),
                 query="what tests cover go")
    assert "tests/test_core.py" in {i.path for i in about.items if i.kind == SKELETON}


def test_test_file_bodies_remain_eligible(repo, store, index):
    """Only skeletons are filtered: a test body can still demonstrate usage."""
    repo.write("pkg/__init__.py", "")
    repo.write("tests/test_core.py", "def test_x():\n    assert True\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))
    rows = list(store.conn.execute(
        "SELECT c.id, c.start_line, c.end_line, c.text, f.path FROM chunks c "
        "JOIN files f ON f.id = c.file_id WHERE f.path = 'tests/test_core.py'"
    ))
    hits = [hit(r["path"], r["start_line"], r["end_line"], r["text"],
                score=1.0, chunk_id=int(r["id"])) for r in rows]
    packed = pack(store, repo_id, "/repo", hits, budget=Budget(total=20_000),
                  query="how does go work")
    assert any(i.kind == BODY and i.path == "tests/test_core.py" for i in packed.items)


# -- evidence set -------------------------------------------------------------


def test_evidence_set_membership_and_snapping():
    evidence = EvidenceSet(items=[
        EvidenceItem(kind=BODY, text="x", n_tokens=1, path="a.py",
                     start_line=10, end_line=20),
    ])
    assert evidence.covers("a.py", 12, 15)
    assert evidence.covers("a.py", 10, 20)          # the exact span
    # Overlap is not enough: 5-12 claims lines 5-9, which were never shown.
    assert not evidence.covers("a.py", 5, 12)
    assert evidence.enclosing("a.py", 5, 12) == (10, 20)   # ...but it repairs
    assert not evidence.covers("a.py", 30, 40)
    assert not evidence.covers("b.py", 10, 20)
    assert evidence.enclosing("a.py", 12, 15) == (10, 20)
    assert evidence.enclosing("a.py", 30, 40) is None


def test_rendered_headings_carry_the_citation_format():
    evidence = EvidenceSet(items=[
        EvidenceItem(kind=BODY, text="code", n_tokens=1, path="a.py",
                     start_line=1, end_line=5, label="thing"),
    ])
    assert "### [a.py:1-5]" in evidence.render()


def test_card_reports_modules_when_analysis_has_run(repo, store, index):
    from repolens.core.analyze.pipeline import analyze_repo

    repo.write("pkg/__init__.py", "")
    repo.write("pkg/core.py", "def go():\n    return 1\n")
    index()
    repo_id = store.upsert_repo(str(repo.root))
    analyze_repo(store, repo_id, repo.root)
    card = build_card(store, repo_id, str(repo.root))
    assert "## Modules" in card.text and card.n_tokens > 0
