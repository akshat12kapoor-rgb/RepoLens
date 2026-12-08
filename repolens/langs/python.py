from __future__ import annotations

import textwrap

from tree_sitter import Node

from repolens.core.types import ImportRef
from repolens.langs.base import MAX_DOCSTRING_CHARS, TreeSitterLanguage, _text


class PythonLanguage(TreeSitterLanguage):
    name = "python"
    ts_name = "python"
    extensions = (".py", ".pyi")

    DEF_NODES = {"function_definition": "function", "class_definition": "class"}
    WRAPPERS = frozenset({"decorated_definition"})
    WRAPPED_FIELD = "definition"
    # `if TYPE_CHECKING:` and `try: import x except ImportError:` guard real
    # definitions at module scope often enough to be worth descending into.
    DESCEND = frozenset({"if_statement", "try_statement", "with_statement", "block",
                         "else_clause", "elif_clause", "except_clause"})
    IMPORT_NODES = frozenset(
        {"import_statement", "import_from_statement", "future_import_statement"}
    )
    TEST_NAME_HINTS = ("test_", "_test.py", "conftest")

    def docstring(self, def_node, span_node, body, source):
        if body is None or not body.named_children:
            return None
        node = body.named_children[0]
        # The grammar has spelled a leading docstring three different ways
        # across versions: wrapped in an expression_statement, as a bare
        # `string`, and (1.29+) as a dedicated `docstring` node. Accept all
        # three -- this detail has broken twice, so recognising the shape is
        # cheaper than tracking the grammar.
        if node.type == "expression_statement" and node.named_children:
            node = node.named_children[0]
        if node.type not in ("string", "docstring"):
            return None
        content = next(
            (c for c in node.named_children if c.type == "string_content"), None
        )
        raw = _text(content, source) if content is not None else _text(node, source)
        return textwrap.dedent(raw).strip()[:MAX_DOCSTRING_CHARS]

    def parse_import(self, node: Node, source: bytes) -> list[ImportRef]:
        raw = _text(node, source)
        line = node.start_point[0] + 1

        if node.type == "future_import_statement":
            names = tuple(self._dotted(c, source) for c in node.named_children)
            return [ImportRef(module="__future__", raw=raw, line=line,
                              names=tuple(n for n in names if n))]

        if node.type == "import_statement":
            out = []
            for child in node.named_children:
                mod = self._dotted(child, source)
                if mod:
                    out.append(ImportRef(module=mod, raw=raw, line=line))
            return out

        module_node = node.child_by_field_name("module_name")
        level, module = 0, ""
        if module_node is not None:
            if module_node.type == "relative_import":
                prefix = module_node.child(0)
                level = len(_text(prefix, source)) if prefix is not None else 1
                inner = module_node.child_by_field_name("name")
                if inner is None:  # `from . import x`
                    inner = next(
                        (c for c in module_node.named_children if c.type == "dotted_name"),
                        None,
                    )
                module = self._dotted(inner, source) if inner is not None else ""
            else:
                module = self._dotted(module_node, source)

        # Identity comparison is unsafe: child_by_field_name returns a fresh
        # wrapper each call, so the module node is matched by byte span.
        module_span = (
            (module_node.start_byte, module_node.end_byte) if module_node else None
        )
        names: list[str] = []
        for child in node.named_children:
            if (child.start_byte, child.end_byte) == module_span:
                continue
            if child.type == "wildcard_import":
                names.append("*")
            elif child.type in ("dotted_name", "aliased_import", "identifier"):
                n = self._dotted(child, source)
                if n:
                    names.append(n)
        return [
            ImportRef(
                module=module, raw=raw, line=line, names=tuple(names),
                level=level, is_relative=level > 0,
            )
        ]

    @staticmethod
    def _dotted(node: Node | None, source: bytes) -> str:
        if node is None:
            return ""
        if node.type == "aliased_import":
            inner = node.child_by_field_name("name")
            return _text(inner, source) if inner is not None else ""
        if node.type in ("dotted_name", "identifier"):
            return _text(node, source)
        return ""
