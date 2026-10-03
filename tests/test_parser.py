from repolens.core.indexer.parser import is_test_file, parse_source


def parse(path, src):
    return parse_source(path, src)


def test_python_symbol_tree_and_kinds():
    p = parse("m.py", '''
class Service:
    """Does a thing."""

    @property
    def name(self):
        return "s"

def free():
    pass
''')
    kinds = {s.qualname: s.kind for s in p.symbols}
    assert kinds == {"Service": "class", "Service.name": "method", "free": "function"}
    svc = next(s for s in p.symbols if s.qualname == "Service")
    assert svc.docstring == "Does a thing."
    name = next(s for s in p.symbols if s.qualname == "Service.name")
    # The decorator belongs to the symbol, so the span must start at '@property'.
    assert "@property" in name.signature
    assert name.parent_index == p.symbols.index(svc)


def test_python_import_forms():
    p = parse("m.py", """
from __future__ import annotations
from . import sibling
from ..pkg.mod import A, B as C
import os.path
from x import *
""")
    got = {(i.module, i.names, i.level) for i in p.imports}
    assert ("__future__", ("annotations",), 0) in got
    assert ("", ("sibling",), 1) in got
    assert ("pkg.mod", ("A", "B"), 2) in got
    assert ("os.path", (), 0) in got
    assert ("x", ("*",), 0) in got


def test_python_guarded_imports_are_found():
    p = parse("m.py", """
try:
    import ujson as json
except ImportError:
    import json
""")
    assert {i.module for i in p.imports} == {"ujson", "json"}


def test_typescript_symbols_and_imports():
    p = parse("m.tsx", """
import React, {useState} from "react";
import {Foo} from "../lib/foo";
export const useThing = (a: number) => a + 1;
export class Widget { render() { return null; } }
interface Props { a: string }
""")
    kinds = {s.qualname: s.kind for s in p.symbols}
    assert kinds["useThing"] == "function"
    assert kinds["Widget"] == "class"
    assert kinds["Widget.render"] == "method"
    assert kinds["Props"] == "interface"
    # `export const` is part of the definition as written.
    assert p.symbols[0].signature.startswith("export const useThing")
    mods = {i.module for i in p.imports}
    assert mods == {"react", "../lib/foo"}
    assert next(i for i in p.imports if i.module == "../lib/foo").is_relative


def test_go_symbols_and_imports():
    p = parse("m.go", """
package main

import (
    "fmt"
    ctx "context"
)

type Server struct { addr string }

func (s *Server) Start() error { return nil }

func main() { fmt.Println("x") }
""")
    kinds = {s.name: s.kind for s in p.symbols}
    assert kinds["Server"] == "type"
    assert kinds["Start"] == "method"
    assert kinds["main"] == "function"
    assert {i.module for i in p.imports} == {"fmt", "context"}


def test_syntax_errors_degrade_but_still_yield_symbols():
    p = parse("m.py", "def ok():\n    pass\n\ndef broken(:\n")
    assert p.ok is False
    assert any(s.name == "ok" for s in p.symbols)


def test_unknown_language_is_still_indexable():
    p = parse("notes.md", "# Title\n\nbody\n")
    assert p.lang == "markdown"
    assert p.symbols == []


def test_test_file_detection():
    assert is_test_file("tests/test_thing.py")
    assert is_test_file("pkg/thing_test.go")
    assert is_test_file("src/Widget.spec.tsx")
    assert not is_test_file("src/widget.tsx")


def test_javascript_test_blocks_become_symbols():
    """A spec file is anonymous arrow functions all the way down; without this
    a 2000-line suite indexes as zero symbols."""
    p = parse("thing.spec.ts", """
import {describe, it, test} from "vitest";

describe("Loader", () => {
  it.skip("resolves a ts config", async () => {});
  describe("nested", () => {
    test(`template title`, () => {});
  });
});
""")
    quals = {s.qualname: s.kind for s in p.symbols}
    assert quals["Loader"] == "test"
    assert quals["Loader.resolves a ts config"] == "test"
    assert quals["Loader.nested.template title"] == "test"


def test_conditionally_registered_test_suites_are_found():
    p = parse("x.spec.ts", """
describe.runIf(isServe)("serve", () => {
  test("linked css", async () => {});
});
""")
    quals = {s.qualname for s in p.symbols}
    assert quals == {"serve", "serve.linked css"}


def test_ordinary_dot_test_calls_are_not_test_blocks():
    p = parse("m.js", """
const re = /x/;
if (re.test("x")) { console.log(1); }
""")
    assert p.symbols == []


def test_definitions_inside_environment_guards_are_found():
    p = parse("thing.spec.ts", """
import {test} from "vitest";
if (isBuild) {
  test("should render", async () => {});
}
try {
  function fallback() {}
} catch (e) {}
""")
    names = {s.name for s in p.symbols}
    assert "should render" in names
    assert "fallback" in names
