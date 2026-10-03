from __future__ import annotations

from tree_sitter import Node

from repolens.core.types import ImportRef
from repolens.langs.base import TreeSitterLanguage, _text


class GoLanguage(TreeSitterLanguage):
    name = "go"
    ts_name = "go"
    extensions = (".go",)

    DEF_NODES = {
        "function_declaration": "function",
        "method_declaration": "method",
        "type_spec": "type",
    }
    # A type/const block wraps its specs; descend so each spec becomes a symbol.
    DESCEND = frozenset({"type_declaration", "const_declaration", "var_declaration"})
    IMPORT_NODES = frozenset({"import_declaration"})
    TEST_NAME_HINTS = ("_test.go",)

    def parse_import(self, node: Node, source: bytes) -> list[ImportRef]:
        out: list[ImportRef] = []
        for spec in _walk(node, "import_spec"):
            path = spec.child_by_field_name("path")
            if path is None:
                continue
            out.append(
                ImportRef(
                    module=_text(path, source).strip('"`'),
                    raw=_text(spec, source),
                    line=spec.start_point[0] + 1,
                )
            )
        return out


def _walk(node: Node, want: str):
    stack = list(node.named_children)
    while stack:
        n = stack.pop()
        if n.type == want:
            yield n
        else:
            stack.extend(n.named_children)
