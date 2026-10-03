from __future__ import annotations

from tree_sitter import Node

from repolens.core.types import ImportRef
from repolens.langs.base import TreeSitterLanguage, _text


class RustLanguage(TreeSitterLanguage):
    name = "rust"
    ts_name = "rust"
    extensions = (".rs",)

    DEF_NODES = {
        "function_item": "function",
        "struct_item": "type",
        "enum_item": "type",
        "trait_item": "interface",
        "mod_item": "module",
        "type_item": "type",
    }
    DESCEND = frozenset({"declaration_list", "source_file"})
    IMPORT_NODES = frozenset({"use_declaration"})

    def custom_def(self, node: Node) -> tuple[str, Node] | None:
        # `impl Foo` and `impl Trait for Foo` name themselves via the type field.
        if node.type != "impl_item":
            return None
        target = node.child_by_field_name("type")
        return ("impl", target) if target is not None else None

    def parse_import(self, node: Node, source: bytes) -> list[ImportRef]:
        arg = node.child_by_field_name("argument")
        if arg is None:
            return []
        text = _text(arg, source)
        # `use a::b::{c, d}` -> module 'a::b', names c,d. Brace groups are kept
        # whole; resolution in M3 expands them against the crate layout.
        head, _, tail = text.partition("::{")
        names = tuple(
            n.strip() for n in tail.rstrip("}").split(",") if n.strip()
        ) if tail else ()
        return [
            ImportRef(
                module=head.strip(),
                raw=_text(node, source),
                line=node.start_point[0] + 1,
                names=names,
                is_relative=head.startswith(("self", "super", "crate")),
            )
        ]
