"""Which repositories the server knows about.

The index itself lives with the repo, at `<repo>/.repolens/index.db`, so the
server stores no repository data -- only a mapping from a stable id to a path.
The id is derived from the absolute path rather than assigned, which makes
`POST /repos` idempotent: registering the same checkout twice returns the same
id, across restarts.

Path confinement is the one piece of real access control here. The API takes a
filesystem path and will index and then serve the contents of whatever it is
given, so a server started with a root may only ever be pointed inside that
root.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

ID_LENGTH = 12


def state_dir() -> Path:
    return Path(os.environ.get("REPOLENS_STATE", Path.home() / ".repolens"))


def repo_id_for(path: Path) -> str:
    return hashlib.sha256(str(path).encode()).hexdigest()[:ID_LENGTH]


class PathRefused(ValueError):
    """The path does not exist, is not a directory, or is outside the root."""


@dataclass
class Repo:
    id: str
    path: Path

    def as_dict(self) -> dict:
        return {"repo_id": self.id, "path": str(self.path)}


class Registry:
    def __init__(self, root: Path | None = None, state: Path | None = None):
        self.root = Path(root).resolve() if root else None
        self._file = (state or state_dir()) / "registry.json"
        self._lock = threading.Lock()
        self._repos: dict[str, Path] = {}
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self._file.read_text())
        except (OSError, ValueError):
            return
        for rid, path in (raw.get("repos") or {}).items():
            self._repos[rid] = Path(path)

    def _save(self) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        payload = {"repos": {rid: str(p) for rid, p in self._repos.items()}}
        tmp = self._file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self._file)  # atomic: an interrupted write cannot truncate it

    def _check(self, path: Path) -> Path:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_dir():
            raise PathRefused(f"not a directory: {resolved}")
        if self.root is not None and not resolved.is_relative_to(self.root):
            raise PathRefused(f"outside the server root {self.root}: {resolved}")
        return resolved

    def register(self, path: Path) -> Repo:
        resolved = self._check(path)
        rid = repo_id_for(resolved)
        with self._lock:
            if self._repos.get(rid) != resolved:
                self._repos[rid] = resolved
                self._save()
        return Repo(id=rid, path=resolved)

    def get(self, repo_id: str) -> Repo:
        with self._lock:
            path = self._repos.get(repo_id)
        if path is None:
            raise KeyError(repo_id)
        # Re-checked on every lookup: the root may have changed since the entry
        # was written, and a stale entry must not outlive its confinement.
        return Repo(id=repo_id, path=self._check(path))

    def list(self) -> list[Repo]:
        with self._lock:
            items = sorted(self._repos.items(), key=lambda kv: str(kv[1]))
        return [Repo(id=rid, path=path) for rid, path in items]

    def forget(self, repo_id: str) -> bool:
        """Drop the mapping. The repo's own index on disk is left alone."""
        with self._lock:
            existed = self._repos.pop(repo_id, None) is not None
            if existed:
                self._save()
        return existed
