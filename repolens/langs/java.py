from __future__ import annotations

from tree_sitter import Node

from repolens.core.types import ImportRef
from repolens.langs.base import TreeSitterLanguage, _text


class JavaLanguage(TreeSitterLanguage):
    name = "java"
    ts_name = "java"
    extensions = (".java",)

    DEF_NODES = {
        "class_declaration": "class",
        "interface_declaration": "interface",
        "enum_declaration": "enum",
        "record_declaration": "class",
        "method_declaration": "method",
        "constructor_declaration": "method",
    }
    DESCEND = frozenset({"class_body", "interface_body", "enum_body", "program"})
    IMPORT_NODES = frozenset({"import_declaration"})
    TEST_NAME_HINTS = ("test",)

    def parse_import(self, node: Node, source: bytes) -> list[ImportRef]:
        raw = _text(node, source)
        module = raw.removeprefix("import").replace("static", "", 1).strip().rstrip(";")
        return [ImportRef(module=module.strip(), raw=raw, line=node.start_point[0] + 1)]
