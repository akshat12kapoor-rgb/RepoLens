from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

from repolens.core.indexer.pipeline import Indexer, IndexOptions
from repolens.core.store.db import Store


@pytest.fixture
def repo(tmp_path: Path):
    class Repo:
        root = tmp_path

        def write(self, rel: str, body: str, *, dedent: bool = True) -> Path:
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(textwrap.dedent(body).lstrip("\n") if dedent else body)
            # Coarse mtime resolution would let the stat fast-path skip a file
            # that changed within the same second; tests bump it explicitly.
            return p

        def touch_future(self, rel: str, delta: int = 10) -> None:
            p = tmp_path / rel
            st = p.stat()
            os.utime(p, (st.st_atime, st.st_mtime + delta))

    return Repo()


@pytest.fixture
def store(repo):
    s = Store.open(repo.root)
    yield s
    s.close()


@pytest.fixture
def index(repo, store):
    def run(**kw):
        return Indexer(repo.root, store, IndexOptions(**kw)).run()

    return run
