from repolens.core.indexer.chunker import MAX_TOKENS, chunk_file, content_sha
from repolens.core.indexer.parser import parse_source


def chunks_for(path: str, src: str):
    return chunk_file(path, src, parse_source(path, src))


SAMPLE = '''
"""Module docstring."""
import os

CONST = 1


def alpha():
    return 1


def beta():
    return 2


class Gamma:
    def method(self):
        return 3
'''


def test_chunk_text_is_the_exact_source_span():
    """The citation invariant: every chunk's text is byte-identical to the
    lines it claims. Everything downstream trusts this."""
    src = SAMPLE
    lines = src.split("\n")
    for c in chunks_for("m.py", src):
        expected = "\n".join(lines[c.start_line - 1 : c.end_line])
        assert c.text == expected, f"{c.label} at {c.start_line}-{c.end_line}"


def test_chunks_are_ordered_disjoint_and_cover_every_definition():
    cs = chunks_for("m.py", SAMPLE)
    spans = [(c.start_line, c.end_line) for c in cs]
    assert spans == sorted(spans)
    for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
        assert next_start > prev_end, "parsed files must not produce overlaps"
    covered = {ln for c in cs for ln in range(c.start_line, c.end_line + 1)}
    for name in ("def alpha", "def beta", "class Gamma"):
        line = SAMPLE.split("\n").index(next(l for l in SAMPLE.split("\n") if name in l)) + 1
        assert line in covered


def test_small_neighbours_coalesce_but_stay_within_the_ceiling():
    src = "\n".join(f"def f{i}():\n    return {i}\n" for i in range(40))
    cs = chunks_for("m.py", src)
    assert len(cs) < 40, "tiny sibling functions should merge"
    assert all(c.n_tokens <= MAX_TOKENS for c in cs)
    assert any("," in c.label for c in cs), "merged chunks name their members"


def test_oversized_symbol_splits_at_its_own_children():
    body = "\n".join(f"        x{i} = {i}" for i in range(400))
    src = "class Big:\n" + "\n".join(
        f"    def m{k}(self):\n{body}\n" for k in range(4)
    )
    cs = chunks_for("m.py", src)
    parts = [c for c in cs if "part" in c.label]
    assert len(parts) > 1
    assert all(c.n_tokens <= MAX_TOKENS for c in parts)
    # Parts must tile the class exactly: no gaps, no overlaps, no lost lines.
    assert parts[0].start_line == 1
    for a, b in zip(parts, parts[1:]):
        assert b.start_line == a.end_line + 1
    assert parts[-1].end_line == len(src.split("\n")) - 1
    # Greedy furthest-fit: no two neighbouring parts could have been one.
    for a, b in zip(parts, parts[1:]):
        assert a.n_tokens + b.n_tokens > MAX_TOKENS


def test_unparsed_files_window_with_overlap():
    src = "\n\n".join(f"# Section {i}\n" + "text line\n" * 20 for i in range(30))
    cs = chunks_for("notes.md", src)
    assert len(cs) > 1
    assert all(c.n_tokens <= MAX_TOKENS for c in cs)
    # Overlap is deliberate here: it bridges a concept split across a seam.
    assert any(b.start_line <= a.end_line for a, b in zip(cs, cs[1:]))


def test_a_single_unsplittable_line_still_emits():
    cs = chunks_for("m.py", "x = '" + "y" * 40_000 + "'\n")
    assert len(cs) == 1 and cs[0].start_line == 1


def test_empty_and_whitespace_files_yield_nothing():
    assert chunks_for("m.py", "") == []
    assert chunks_for("m.py", "\n\n   \n") == []


def test_content_sha_tracks_content_not_position():
    a = content_sha("pkg/a.py", "pkg.a.f", "def f():\n    return 1")
    same = content_sha("pkg/a.py", "pkg.a.f", "def f():\n    return 1")
    edited = content_sha("pkg/a.py", "pkg.a.f", "def f():\n    return 2")
    assert a == same and a != edited


def test_editing_one_function_leaves_its_siblings_cacheable():
    """The embedding-cache property: a change re-embeds the changed chunk only."""
    before = chunks_for("m.py", SAMPLE)
    after = chunks_for("m.py", SAMPLE.replace("return 2", "return 22"))
    unchanged = {c.content_sha for c in before} & {c.content_sha for c in after}
    assert len(unchanged) >= len(before) - 2


def test_no_chunk_exceeds_the_ceiling_except_an_atomic_line():
    """Regression: the split cap used to fold the entire remaining tail into
    the last part, producing chunks 30x over the ceiling."""
    src = "\n".join(f"key_{i} = 'value {i}'" for i in range(60_000))
    cs = chunks_for("data.py", src)
    over = [c for c in cs if c.n_tokens > MAX_TOKENS]
    assert not over, f"{len(over)} chunks over ceiling, largest {max(c.n_tokens for c in over)}"
    # and nothing is silently lost from the front of the file
    assert cs[0].start_line == 1


def test_long_unparsed_file_stays_within_the_ceiling():
    src = "\n".join("x" * 300 for _ in range(20_000))
    cs = chunks_for("blob.txt", src)
    assert all(c.n_tokens <= MAX_TOKENS for c in cs)
