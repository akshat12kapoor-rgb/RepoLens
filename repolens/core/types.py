"""Core value types shared across the indexer, analyzer and retriever.

These are deliberately plain dataclasses with no DB awareness: the parser
produces them, the chunker consumes them, and the store maps them to rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ImportRef:
    """A single import site, unresolved.

    Resolution to a concrete file happens in the analyzer (M3); the indexer
    only records what the source literally said.
    """

    module: str  # 'os.path', './utils', 'github.com/x/y'
    raw: str  # literal source text of the statement
    line: int
    names: tuple[str, ...] = ()  # symbols pulled out of the module, if listed
    level: int = 0  # leading dots for Python relative imports
    is_relative: bool = False


@dataclass(slots=True)
class Symbol:
    kind: str  # function | class | method | const | type | interface
    name: str
    qualname: str
    signature: str
    docstring: str | None
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    start_byte: int
    end_byte: int
    body_start_line: int | None = None  # first line of the body, for skeletons
    parent_index: int | None = None  # index into ParsedFile.symbols
    children: list[int] = field(default_factory=list)


@dataclass(slots=True)
class ParsedFile:
    lang: str
    symbols: list[Symbol]
    imports: list[ImportRef]
    ok: bool  # parsed without ERROR nodes
    import_header: str = ""  # the import block, for context re-attachment


@dataclass(slots=True)
class Chunk:
    ord: int
    start_line: int
    end_line: int
    text: str  # the exact source span, byte-for-byte
    content_sha: str  # cache key for embeddings
    n_tokens: int
    symbol_index: int | None = None  # index into ParsedFile.symbols
    label: str = ""  # 'module', 'parse_config', 'MyClass (part 2/3)'


@dataclass(slots=True)
class WalkedFile:
    path: str  # repo-relative, posix separators
    abspath: str
    size: int
    mtime: int


@dataclass
class IndexStats:
    scanned: int = 0
    unchanged: int = 0
    added: int = 0
    modified: int = 0
    deleted: int = 0
    skipped: int = 0
    parse_failures: int = 0
    symbols: int = 0
    chunks: int = 0
    loc: int = 0
    elapsed_s: float = 0.0

    def line(self) -> str:
        return (
            f"{self.scanned} files scanned · +{self.added} ~{self.modified} "
            f"-{self.deleted} ={self.unchanged} · {self.symbols} symbols · "
            f"{self.chunks} chunks · {self.loc:,} LOC · {self.elapsed_s:.2f}s"
        )
