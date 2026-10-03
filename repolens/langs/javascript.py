from __future__ import annotations

from tree_sitter import Node

from repolens.core.types import ImportRef
from repolens.langs.base import TreeSitterLanguage, _text

_FUNC_VALUES = {"arrow_function", "function_expression", "function", "class"}

# `describe('x', () => ...)` is an anonymous arrow function as far as the
# grammar is concerned, so a 2000-line spec file yields zero symbols. Those
# strings are the most citable thing in a test suite, so they are lifted into
# real symbols -- which also gives M5 something to attach coverage edges to.
_TEST_BLOCKS = frozenset({
    "describe", "it", "test", "suite", "context", "bench", "given", "when",
})


class JavaScriptLanguage(TreeSitterLanguage):
    name = "javascript"
    ts_name = "javascript"
    extensions = (".js", ".jsx", ".mjs", ".cjs")

    DEF_NODES = {
        "function_declaration": "function",
        "generator_function_declaration": "function",
        "class_declaration": "class",
        "method_definition": "function",
        "abstract_class_declaration": "class",
        "interface_declaration": "interface",
        "type_alias_declaration": "type",
        "enum_declaration": "enum",
        "abstract_method_signature": "method",
    }
    WRAPPERS = frozenset({"export_statement"})
    WRAPPED_FIELD = "declaration"
    DESCEND = frozenset({
        "lexical_declaration", "variable_declaration", "statement_block",
        "internal_module", "module", "namespace_declaration", "ambient_declaration",
        "expression_statement",  # top-level describe(...) lives inside one
        # Definitions and whole test suites are routinely wrapped in an
        # environment guard (`if (isBuild) { test(...) }`).
        "if_statement", "else_clause", "try_statement", "catch_clause",
        "finally_clause", "labeled_statement",
    })
    IMPORT_NODES = frozenset({"import_statement", "export_statement"})
    TEST_NAME_HINTS = (".test.", ".spec.", "_test.")

    def custom_def(self, node: Node) -> tuple[str, Node] | None:
        # `const useThing = () => {...}` and `export default class X` carry the
        # name on the declarator, not on the function node.
        title = self._test_block_name(node)
        if title is not None:
            return ("test", title)
        if node.type != "variable_declarator":
            return None
        value = node.child_by_field_name("value")
        if value is None or value.type not in _FUNC_VALUES:
            return None
        name = node.child_by_field_name("name")
        if name is None or name.type != "identifier":
            return None
        return ("class" if value.type == "class" else "function", name)

    def _test_block_name(self, node: Node) -> Node | None:
        """The title string of a `describe('...', fn)` style call, if this is one."""
        if node.type != "call_expression":
            return None
        fn = node.child_by_field_name("function")
        # `describe.runIf(cond)(...)` and `it.each([...])(...)`: the callee is
        # itself a call, so unwrap until an identifier or member is reached.
        for _ in range(4):
            if fn is None or fn.type != "call_expression":
                break
            fn = fn.child_by_field_name("function")
        if fn is None:
            return None
        if fn.type == "identifier":
            head = fn
        elif fn.type == "member_expression":
            # `it.skip`, `describe.each` -- keyed on the object, so an ordinary
            # `pattern.test(s)` call is not mistaken for a test block.
            head = fn.child_by_field_name("object")
        else:
            return None
        if head is None or head.type != "identifier":
            return None
        if head.text is None or head.text.decode() not in _TEST_BLOCKS:
            return None
        args = node.child_by_field_name("arguments")
        if args is None or not args.named_children:
            return None
        first = args.named_children[0]
        if first.type not in ("string", "template_string"):
            return None
        return next(
            (c for c in first.named_children if c.type in ("string_fragment", "string_content")),
            None,
        )

    def body_for(self, def_node: Node) -> Node | None:
        if def_node.type != "call_expression":
            return super().body_for(def_node)
        args = def_node.child_by_field_name("arguments")
        if args is None:
            return None
        for arg in reversed(args.named_children):
            if arg.type in ("arrow_function", "function_expression", "function"):
                return arg.child_by_field_name("body")
        return None

    def span_for(self, node: Node) -> Node:
        if node.type == "call_expression":
            # Own the whole statement, including the trailing `);`.
            parent = node.parent
            return parent if parent is not None and parent.type == "expression_statement" else node
        # Climb past `const` / `export` so the chunk reads as written in source,
        # but only while this declarator is the sole thing being declared.
        span = node
        parent = node.parent
        while parent is not None and parent.type in (
            "lexical_declaration", "variable_declaration", "export_statement"
        ):
            if len([c for c in parent.named_children if c.type == "variable_declarator"]) > 1:
                break
            span, parent = parent, parent.parent
        return span

    def parse_import(self, node: Node, source: bytes) -> list[ImportRef]:
        src = node.child_by_field_name("source")
        if src is None:
            return []  # a plain `export`, not a re-export
        module = _text(src, source).strip("\"'`")
        if not module:
            return []
        names: list[str] = []
        for spec in _descendants(node, "import_specifier", "export_specifier"):
            name_node = spec.child_by_field_name("name")
            if name_node is not None:
                names.append(_text(name_node, source))
        src_span = (src.start_byte, src.end_byte)
        for n in _descendants(node, "identifier"):
            if (n.start_byte, n.end_byte) != src_span:
                names.append(_text(n, source))
        return [
            ImportRef(
                module=module,
                raw=_text(node, source),
                line=node.start_point[0] + 1,
                names=tuple(dict.fromkeys(names)),
                is_relative=module.startswith("."),
            )
        ]


def _descendants(node: Node, *types: str):
    stack = list(node.named_children)
    while stack:
        n = stack.pop()
        if n.type in types:
            yield n
        stack.extend(n.named_children)


class TypeScriptLanguage(JavaScriptLanguage):
    name = "typescript"
    ts_name = "typescript"
    extensions = (".ts", ".mts", ".cts")


class TsxLanguage(JavaScriptLanguage):
    name = "tsx"
    ts_name = "tsx"
    extensions = (".tsx",)
