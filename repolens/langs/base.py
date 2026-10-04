"""Language support.

Adding a language means adding one subclass here and registering it. Nothing
else in the system knows a language exists -- the chunker, store and retriever
all work off `ParsedFile`.

The traversal is declarative: subclasses list which tree-sitter node types are
definitions, which are transparent wrappers (decorators, `export`), and which
to descend through. Import extraction is the one genuinely per-language part.
"""

from __future__ import annotations

import threading
from typing import Iterable

from tree_sitter import Node
from tree_sitter_language_pack import get_parser

from repolens.core.types import ImportRef, ParsedFile, Symbol

_local = threading.local()

MAX_SIGNATURE_CHARS = 400
MAX_DOCSTRING_CHARS = 1200
MAX_IMPORT_DEPTH = 64  # nesting guard only; see _import_nodes
MAX_HEADER_CHARS = 2000


def _parser(ts_name: str):
    """Parsers hold mutable state and are not thread-safe; keep one per thread."""
    cache = getattr(_local, "parsers", None)
    if cache is None:
        cache = _local.parsers = {}
    if ts_name not in cache:
        cache[ts_name] = get_parser(ts_name)
    return cache[ts_name]


def _text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", "replace")


class TreeSitterLanguage:
    name: str = "unknown"
    ts_name: str = ""
    extensions: tuple[str, ...] = ()

    DEF_NODES: dict[str, str] = {}
    WRAPPERS: frozenset[str] = frozenset()  # transparent: decorator, export, ...
    WRAPPED_FIELD: str = "definition"
    DESCEND: frozenset[str] = frozenset()
    IMPORT_NODES: frozenset[str] = frozenset()
    NAME_FIELD: str = "name"
    BODY_FIELD: str = "body"
    TEST_PATH_HINTS: tuple[str, ...] = ("test", "tests", "spec", "__tests__")
    TEST_NAME_HINTS: tuple[str, ...] = ()

    # -- entry point ----------------------------------------------------------

    def parse(self, source: bytes) -> ParsedFile:
        tree = _parser(self.ts_name).parse(source)
        root = tree.root_node
        symbols: list[Symbol] = []
        for child in root.named_children:
            self._visit(child, source, "", None, None, symbols)
        imports = self.extract_imports(root, source)
        return ParsedFile(
            lang=self.name,
            symbols=symbols,
            imports=imports,
            ok=not root.has_error,
            import_header=self._header(imports, source),
        )

    def is_test_file(self, path: str) -> bool:
        low = path.lower()
        parts = low.split("/")
        base = parts[-1]
        if any(p in self.TEST_PATH_HINTS for p in parts[:-1]):
            return True
        return any(h in base for h in self.TEST_NAME_HINTS)

    # -- symbol walk ----------------------------------------------------------

    def _visit(
        self,
        node: Node,
        source: bytes,
        parent_qual: str,
        parent_idx: int | None,
        parent_kind: str | None,
        out: list[Symbol],
    ) -> None:
        kind: str | None = None
        def_node = span_node = node
        name_node: Node | None = None

        if node.type in self.WRAPPERS:
            inner = node.child_by_field_name(self.WRAPPED_FIELD)
            if inner is not None and inner.type in self.DEF_NODES:
                # Span covers the wrapper so decorators travel with the symbol.
                kind, def_node, span_node = self.DEF_NODES[inner.type], inner, node
        elif node.type in self.DEF_NODES:
            kind = self.DEF_NODES[node.type]
        else:
            custom = self.custom_def(node)
            if custom is not None:
                kind, name_node = custom
                span_node = self.span_for(node)

        if kind is None:
            if node.type in self.DESCEND or node.type in self.WRAPPERS:
                for child in node.named_children:
                    self._visit(child, source, parent_qual, parent_idx, parent_kind, out)
            return

        if name_node is None:
            name_node = def_node.child_by_field_name(self.NAME_FIELD)
        if name_node is None:
            return  # anonymous; its contents still belong to the enclosing chunk
        name = _text(name_node, source)

        if parent_kind in ("class", "interface", "impl") and kind == "function":
            kind = "method"

        body = self.body_for(def_node)
        sig_end = body.start_byte if body is not None else def_node.end_byte
        signature = source[span_node.start_byte : sig_end].decode("utf-8", "replace")
        signature = " ".join(signature.split())[:MAX_SIGNATURE_CHARS]

        qualname = f"{parent_qual}.{name}" if parent_qual else name
        idx = len(out)
        out.append(
            Symbol(
                kind=kind,
                name=name,
                qualname=qualname,
                signature=signature,
                docstring=self.docstring(def_node, span_node, body, source),
                start_line=span_node.start_point[0] + 1,
                end_line=span_node.end_point[0] + 1,
                start_byte=span_node.start_byte,
                end_byte=span_node.end_byte,
                body_start_line=(body.start_point[0] + 1) if body is not None else None,
                parent_index=parent_idx,
            )
        )
        if parent_idx is not None:
            out[parent_idx].children.append(idx)

        if body is not None:
            for child in body.named_children:
                self._visit(child, source, qualname, idx, kind, out)

    def custom_def(self, node: Node) -> tuple[str, Node] | None:
        """Hook for definitions that are not a single node type (e.g. `const f = () => {}`)."""
        return None

    def span_for(self, node: Node) -> Node:
        """The source range a custom definition should own. Default: itself."""
        return node

    def body_for(self, def_node: Node) -> Node | None:
        """The node whose children are nested definitions."""
        return def_node.child_by_field_name(self.BODY_FIELD)

    # -- docs -----------------------------------------------------------------

    def docstring(
        self, def_node: Node, span_node: Node, body: Node | None, source: bytes
    ) -> str | None:
        """Default: contiguous comment lines immediately above the definition."""
        lines: list[str] = []
        sib = span_node.prev_sibling
        while sib is not None and sib.type in ("comment", "line_comment", "block_comment"):
            if sib.end_point[0] + 1 < span_node.start_point[0] - len(lines):
                break  # a blank line broke the run
            lines.append(_text(sib, source))
            sib = sib.prev_sibling
        if not lines:
            return None
        return "\n".join(reversed(lines))[:MAX_DOCSTRING_CHARS]

    # -- imports --------------------------------------------------------------

    def extract_imports(self, root: Node, source: bytes) -> list[ImportRef]:
        refs: list[ImportRef] = []
        for node in self._import_nodes(root):
            refs.extend(self.parse_import(node, source))
        refs.sort(key=lambda r: r.line)
        return refs

    def _import_nodes(self, root: Node) -> Iterable[Node]:
        """Every import statement in the file, wherever it sits.

        Not just file scope: a lazy `from .x import y` inside a method (the usual
        way to break an import-time cycle) is still a dependency, and stopping at
        a fixed depth silently dropped them -- Flask's `app.py -> debughelpers`
        was missing from the graph, and so were the tests' links through it.
        The depth cap is only a guard against pathological nesting.
        """
        stack = list(root.named_children)
        depth = {id(n): 0 for n in stack}
        while stack:
            node = stack.pop()
            if node.type in self.IMPORT_NODES:
                yield node
            elif depth[id(node)] < MAX_IMPORT_DEPTH:
                for child in node.named_children:
                    depth[id(child)] = depth[id(node)] + 1
                    stack.append(child)

    def parse_import(self, node: Node, source: bytes) -> list[ImportRef]:
        return []

    def _header(self, imports: list[ImportRef], source: bytes) -> str:
        if not imports:
            return ""
        lines = source.decode("utf-8", "replace").splitlines()
        first = min(i.line for i in imports)
        last = max(i.line for i in imports)
        if last - first > 120:  # scattered lazy imports, not a header block
            last = first + 40
        return "\n".join(lines[first - 1 : last])[:MAX_HEADER_CHARS]


class GenericLanguage:
    """Fallback for files with no grammar: no symbols, window chunking only."""

    def __init__(self, name: str = "text"):
        self.name = name

    def parse(self, source: bytes) -> ParsedFile:
        return ParsedFile(lang=self.name, symbols=[], imports=[], ok=False)

    def is_test_file(self, path: str) -> bool:
        parts = path.lower().split("/")
        return any(p in ("test", "tests", "spec", "__tests__") for p in parts[:-1])
