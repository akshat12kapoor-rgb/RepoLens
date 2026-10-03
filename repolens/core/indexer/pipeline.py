"""Incremental index run.

Three tiers of work avoidance, cheapest first:

  1. stat  - size and mtime match the recorded values and the file predates the
             last run, so it is assumed unchanged and never read. This is what
             makes re-indexing after a no-op `git pull` take milliseconds.
             `--rehash` disables it.
  2. hash  - the file was read, but its sha256 matches; skip parse and chunk,
             just refresh the stat cache.
  3. parse - the content genuinely changed. Everything for that file is
             replaced in one transaction.

Reading, hashing, parsing and chunking run on a thread pool (tree-sitter
releases the GIL while parsing); all writes happen on the calling thread,
because SQLite connections are not shared across threads.
"""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from repolens.core.indexer.chunker import chunk_file
from repolens.core.indexer.hasher import LoadedFile, load
from repolens.core.indexer.parser import is_test_file, parse_source
from repolens.core.indexer.walker import walk
from repolens.core.store.db import Store
from repolens.core.types import IndexStats, WalkedFile

BATCH = 256

Progress = Callable[[int, int, str], None]


@dataclass
class IndexOptions:
    force: bool = False  # re-parse everything
    rehash: bool = False  # ignore the stat fast-path
    include_generated: bool = False
    workers: int = 8


class Indexer:
    def __init__(self, root: Path, store: Store, options: IndexOptions | None = None):
        self.root = Path(root).resolve()
        self.store = store
        self.opt = options or IndexOptions()

    def run(self, progress: Progress | None = None) -> IndexStats:
        started = time.perf_counter()
        stats = IndexStats()
        repo_id = self.store.upsert_repo(str(self.root), _git_head(self.root))
        state = self.store.file_state(repo_id)
        # "Racily clean", as git calls it: a file written in the same second as
        # the last index, at an identical size, is indistinguishable by stat
        # alone. Anything that recent gets hashed rather than trusted.
        race_floor = self.store.last_indexed(repo_id) - 1

        candidates: list[tuple[WalkedFile, tuple | None]] = []
        seen: set[str] = set()
        for wf in walk(self.root, include_generated=self.opt.include_generated):
            stats.scanned += 1
            seen.add(wf.path)
            prev = state.get(wf.path)
            if (
                prev is not None
                and not self.opt.force
                and not self.opt.rehash
                and prev[2] == wf.size
                and prev[3] == wf.mtime
                and wf.mtime < race_floor
            ):
                stats.unchanged += 1
                continue
            candidates.append((wf, prev))

        total = len(candidates)
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, self.opt.workers)) as pool:
            for start in range(0, total, BATCH):
                batch = candidates[start : start + BATCH]
                results = list(pool.map(self._prepare, batch))
                with self.store.transaction():
                    for (wf, prev), result in zip(batch, results):
                        done += 1
                        if progress:
                            progress(done, total, wf.path)
                        self._commit(repo_id, wf, prev, result, stats)

        gone = [state[p][0] for p in state.keys() - seen]
        self.store.delete_files(gone)
        stats.deleted = len(gone)
        self.store.mark_indexed(repo_id, _git_head(self.root))

        stats.elapsed_s = time.perf_counter() - started
        return stats

    # -- worker thread --------------------------------------------------------

    def _prepare(self, item: tuple[WalkedFile, tuple | None]):
        wf, prev = item
        loaded = load(wf)
        if loaded is None:
            return None  # binary or unreadable
        if prev is not None and prev[1] == loaded.sha256 and not self.opt.force:
            return (loaded, None, None)  # hash-identical: stat refresh only
        parsed = parse_source(wf.path, loaded.text)
        chunks = chunk_file(wf.path, loaded.text, parsed)
        return (loaded, parsed, chunks)

    # -- writer thread --------------------------------------------------------

    def _commit(self, repo_id, wf, prev, result, stats: IndexStats) -> None:
        if result is None:
            stats.skipped += 1
            return
        loaded: LoadedFile = result[0]
        _, parsed, chunks = result

        if parsed is None:
            stats.unchanged += 1
            self.store.touch_stat(prev[0], wf.size, wf.mtime)
            return

        if loaded.is_generated and not self.opt.include_generated:
            stats.skipped += 1
            if prev is not None:  # became generated since the last run
                self.store.delete_files([prev[0]])
            return

        self.store.write_file(
            repo_id,
            file_id=prev[0] if prev else None,
            path=wf.path,
            sha256=loaded.sha256,
            size=wf.size,
            mtime=wf.mtime,
            loc=loaded.loc,
            is_test=is_test_file(wf.path),
            is_generated=loaded.is_generated,
            parsed=parsed,
            chunks=chunks,
        )
        if prev is None:
            stats.added += 1
        else:
            stats.modified += 1
        stats.symbols += len(parsed.symbols)
        stats.chunks += len(chunks)
        stats.loc += loaded.loc
        if not parsed.ok and parsed.symbols == []:
            stats.parse_failures += 1


def _git_head(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None
