"""HTTP API.

A thin shell over `repolens.core`. Every endpoint opens its own `Store`, serves
one request and closes it, because SQLite connections cannot be shared between
threads and FastAPI runs sync handlers in a threadpool.

Two principles shape the surface:

* **Persisted facts are instant; derived facts are explicit.** `/overview`,
  `/modules` and `/coverage` read tables the analyzer already wrote, so they
  answer in milliseconds. Anything needing the graph rebuilt lives behind its
  own endpoint (`/clusters`) or a job, rather than making every overview pay
  for a Leiden run.
* **Long work streams.** Indexing a large repository takes seconds, so it
  returns a job id and reports progress over SSE instead of holding a request
  open. `ask` streams the evidence set before the prose, which is what makes
  bad retrieval visible without waiting for an answer built on it.

This server is local-first and unauthenticated. It binds to loopback by
default, and `--root` confines every path it will accept.
"""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path
from typing import Iterator

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from repolens.api import sse
from repolens.api.jobs import JobManager
from repolens.api.registry import PathRefused, Registry, Repo
from repolens.core.store.db import Store

MAX_QUESTION_CHARS = 2000
MAX_SEARCH_LIMIT = 100
MAX_GRAPH_NODES = 2000


def create_app(root: Path | None = None, state: Path | None = None) -> FastAPI:
    app = FastAPI(
        title="RepoLens",
        version="0.1.0",
        summary="Local-first repository archaeology. Answers carry file-level evidence.",
    )
    app.state.registry = Registry(root=root, state=state)
    app.state.jobs = JobManager()
    app.state.providers = {}
    app.state.provider_lock = threading.Lock()

    # -- helpers ------------------------------------------------------------

    def repo_of(request: Request, repo_id: str) -> Repo:
        try:
            return request.app.state.registry.get(repo_id)
        except KeyError:
            raise HTTPException(404, f"unknown repo_id: {repo_id}")
        except PathRefused as exc:
            raise HTTPException(409, str(exc))

    def opened(repo: Repo) -> tuple[Store, int]:
        store = Store.open(repo.path)
        return store, store.upsert_repo(str(repo.path))

    def embedding_provider(request: Request, name: str = "auto"):
        """Cached: loading a local model per request would dominate latency."""
        cache = request.app.state.providers
        with request.app.state.provider_lock:
            if name not in cache:
                try:
                    from repolens.core.embed.registry import get_provider

                    cache[name] = get_provider(name)
                except Exception:
                    cache[name] = None
            return cache[name]

    def require_index(store: Store, repo_id: int) -> dict:
        """Raises 409 if nothing is indexed. Never closes the store: the
        endpoint that opened it owns its lifetime."""
        counts = store.counts(repo_id)
        if not counts["files"]:
            raise HTTPException(
                409, "repository is not indexed yet — POST /repos/{id}/index first"
            )
        return counts

    # -- meta ---------------------------------------------------------------

    @app.get("/health")
    def health(request: Request) -> dict:
        reg = request.app.state.registry
        return {
            "status": "ok",
            "repos": len(reg.list()),
            "root": str(reg.root) if reg.root else None,
        }

    # -- repositories -------------------------------------------------------

    @app.get("/repos")
    def list_repos(request: Request) -> dict:
        return {"repos": [r.as_dict() for r in request.app.state.registry.list()]}

    @app.post("/repos", status_code=201)
    def add_repo(request: Request, path: str = Body(..., embed=True)) -> dict:
        try:
            repo = request.app.state.registry.register(Path(path))
        except PathRefused as exc:
            raise HTTPException(400, str(exc))
        store, repo_id = opened(repo)
        try:
            counts = store.counts(repo_id)
        finally:
            store.close()
        return {**repo.as_dict(), "indexed": bool(counts["files"]), "counts": counts}

    @app.delete("/repos/{repo_id}")
    def forget_repo(request: Request, repo_id: str) -> dict:
        """Unregisters the path. The repo's own index on disk is left intact."""
        if not request.app.state.registry.forget(repo_id):
            raise HTTPException(404, f"unknown repo_id: {repo_id}")
        return {"forgotten": repo_id}

    # -- indexing -----------------------------------------------------------

    @app.post("/repos/{repo_id}/index", status_code=202)
    def start_index(
        request: Request,
        repo_id: str,
        force: bool = Body(False),
        analyze: bool = Body(True),
        embed: bool = Body(True),
    ) -> dict:
        repo = repo_of(request, repo_id)

        def work(job) -> dict:
            from repolens.core.analyze.pipeline import analyze_repo
            from repolens.core.indexer.pipeline import Indexer, IndexOptions

            # The worker owns this connection: opened and closed inside the
            # thread, never shared with a request handler.
            store = Store.open(repo.path)
            try:
                rid = store.upsert_repo(str(repo.path))
                job.emit("step", {"label": "indexing"})
                stats = Indexer(repo.path, store, IndexOptions(force=force)).run(
                    lambda done, total, path: job.emit(
                        "progress", {"done": done, "total": total, "path": path}
                    )
                )
                out = {"index": stats.line()}

                if analyze:
                    job.emit("step", {"label": "analysing"})
                    result = analyze_repo(
                        store, rid, repo.path,
                        progress=lambda label: job.emit("step", {"label": label}),
                    )
                    out["analysis"] = result.line()
                    out["resolution"] = result.resolution.line()

                if embed:
                    job.emit("step", {"label": "embedding"})
                    provider = embedding_provider(request)
                    if provider is None:
                        out["embeddings"] = "skipped: no embedding provider available"
                    else:
                        from repolens.core.embed.pipeline import embed_repo

                        estats = embed_repo(
                            store, rid, provider,
                            lambda done, total: job.emit(
                                "embedding", {"done": done, "total": total}
                            ),
                        )
                        out["embeddings"] = estats.line()
                return out
            finally:
                store.close()

        job = request.app.state.jobs.submit("index", repo_id, work)
        return {**job.as_dict(), "stream": f"/repos/{repo_id}/jobs/{job.id}"}

    @app.get("/repos/{repo_id}/jobs")
    def list_jobs(request: Request, repo_id: str) -> dict:
        repo_of(request, repo_id)
        return {"jobs": [j.as_dict() for j in request.app.state.jobs.list(repo_id)]}

    @app.get("/repos/{repo_id}/jobs/{job_id}")
    def index_job_stream(request: Request, repo_id: str, job_id: str):
        repo_of(request, repo_id)
        try:
            job = request.app.state.jobs.get(job_id)
        except KeyError:
            raise HTTPException(404, f"unknown job_id: {job_id}")

        def frames() -> Iterator[str]:
            for name, payload in job.stream():
                if name == "ping":
                    yield sse.comment("keepalive")
                else:
                    yield sse.event(name, payload)

        return StreamingResponse(
            frames(), media_type=sse.MEDIA_TYPE, headers=sse.HEADERS
        )

    # -- overview and modules ----------------------------------------------

    @app.get("/repos/{repo_id}/overview")
    def overview(request: Request, repo_id: str) -> dict:
        from repolens.core.context.card import build as build_card

        repo = repo_of(request, repo_id)
        store, rid = opened(repo)
        try:
            counts = require_index(store, rid)
            card = build_card(store, rid, str(repo.path))
            module_rows = _modules(store, rid)
            return {
                "repo": repo.as_dict(),
                "counts": counts,
                "languages": [
                    {"language": name, "files": n, "loc": loc}
                    for name, n, loc in store.language_breakdown(rid)
                ],
                "card": card.text,
                "card_tokens": card.n_tokens,
                "modules": module_rows,
                "findings": {
                    "import_cycles": _cycles(store, rid),
                    "external_dependencies": _externals(store, rid),
                },
                "coverage": _coverage_rollup(store, rid),
                "analyzed": bool(module_rows),
            }
        finally:
            store.close()

    @app.get("/repos/{repo_id}/modules")
    def modules(request: Request, repo_id: str) -> dict:
        repo = repo_of(request, repo_id)
        store, rid = opened(repo)
        try:
            require_index(store, rid)
            return {"modules": _modules(store, rid)}
        finally:
            store.close()

    @app.get("/repos/{repo_id}/modules/{module_id}")
    def module_detail(request: Request, repo_id: str, module_id: int) -> dict:
        repo = repo_of(request, repo_id)
        store, rid = opened(repo)
        try:
            row = store.conn.execute(
                "SELECT id, name, path_prefix, role, summary, fan_in, fan_out, "
                "instability FROM modules WHERE repo_id = ? AND id = ?",
                (rid, module_id),
            ).fetchone()
            if row is None:
                raise HTTPException(404, f"unknown module_id: {module_id}")

            members = store.conn.execute(
                "SELECT f.id, f.path, f.lang, f.loc, f.is_test, mm.centrality, "
                "COALESCE(fm.fan_in, 0) AS fan_in, COALESCE(fm.fan_out, 0) AS fan_out, "
                "c.line_rate, c.static_testers "
                "FROM module_members mm JOIN files f ON f.id = mm.file_id "
                "LEFT JOIN file_metrics fm ON fm.file_id = f.id "
                "LEFT JOIN coverage c ON c.file_id = f.id "
                "WHERE mm.module_id = ? ORDER BY mm.centrality DESC",
                (module_id,),
            ).fetchall()
            member_ids = [int(m["id"]) for m in members]

            return {
                "module": {
                    "id": int(row["id"]), "name": row["name"],
                    "path_prefix": row["path_prefix"], "role": row["role"],
                    "summary": row["summary"], "fan_in": row["fan_in"],
                    "fan_out": row["fan_out"], "instability": row["instability"],
                    "files": len(members),
                },
                "members": [
                    {
                        "file_id": int(m["id"]), "path": m["path"], "lang": m["lang"],
                        "loc": m["loc"], "is_test": bool(m["is_test"]),
                        "centrality": m["centrality"], "fan_in": m["fan_in"],
                        "fan_out": m["fan_out"], "line_rate": m["line_rate"],
                        "testers": json.loads(m["static_testers"] or "[]"),
                    }
                    for m in members
                ],
                "depends_on": _module_neighbours(store, rid, member_ids, out=True),
                "depended_on_by": _module_neighbours(store, rid, member_ids, out=False),
            }
        finally:
            store.close()

    @app.get("/repos/{repo_id}/clusters")
    def clusters(request: Request, repo_id: str) -> dict:
        """Dependency clusters that span modules.

        Rebuilds the graph and re-runs community detection, so it is the one
        read endpoint doing real work -- which is why it is not folded into
        `/overview`.
        """
        from repolens.core.analyze import graph as G
        from repolens.core.analyze import modules as M

        repo = repo_of(request, repo_id)
        store, rid = opened(repo)
        try:
            require_index(store, rid)
            g = G.build(store, rid)
            inferred = M.infer(store, rid, g, G.compute(g))
            paths = {int(r["id"]): r["path"] for r in store.all_files(rid)}
            return {
                "leiden_available": M.leiden_available(),
                "clusters": [
                    {
                        "size": c.size, "modules": c.modules,
                        "files": [paths.get(f, "?") for f in c.files],
                    }
                    for c in inferred.cross_cutting
                ],
            }
        finally:
            store.close()

    # -- graph --------------------------------------------------------------

    @app.get("/repos/{repo_id}/graph")
    def graph(
        request: Request,
        repo_id: str,
        scope: str = Query("module", pattern="^(module|file)$"),
        focus: str | None = None,
        limit: int = Query(300, ge=1, le=MAX_GRAPH_NODES),
    ) -> dict:
        repo = repo_of(request, repo_id)
        store, rid = opened(repo)
        try:
            require_index(store, rid)
            if scope == "module":
                return _module_graph(store, rid, focus)
            return _file_graph(store, rid, focus, limit)
        finally:
            store.close()

    # -- coverage -----------------------------------------------------------

    @app.get("/repos/{repo_id}/coverage")
    def coverage(
        request: Request,
        repo_id: str,
        sort: str = Query("risk", pattern="^(risk|path)$"),
        prefix: str | None = None,
        limit: int = Query(25, ge=1, le=500),
    ) -> dict:
        from repolens.core.analyze import coverage as CV

        repo = repo_of(request, repo_id)
        store, rid = opened(repo)
        try:
            require_index(store, rid)
            rows = CV.risk_report(store, rid, prefix=prefix, limit=None)
            if not rows:
                raise HTTPException(
                    409,
                    "no coverage data — POST /repos/{id}/index with analyze=true, "
                    "then `repolens coverage --run` or supply a report",
                )
            if sort == "path":
                rows = sorted(rows, key=lambda r: r.path)
            return {
                "rollup": _coverage_rollup(store, rid),
                "ranked_by": sort,
                "files": [
                    {
                        "path": r.path, "module": r.module, "risk": r.risk,
                        "pagerank": r.pagerank, "fan_in": r.fan_in,
                        "line_rate": r.line_rate, "source": r.source,
                        "testers": r.testers, "untested": r.untested,
                        "partial": r.partial, "status": r.status,
                    }
                    for r in rows[:limit]
                ],
            }
        finally:
            store.close()

    # -- search -------------------------------------------------------------

    @app.get("/repos/{repo_id}/search")
    def search_endpoint(
        request: Request,
        repo_id: str,
        q: str = Query(..., min_length=1, max_length=MAX_QUESTION_CHARS),
        mode: str = Query("hybrid", pattern="^(hybrid|lexical|semantic)$"),
        limit: int = Query(20, ge=1, le=MAX_SEARCH_LIMIT),
        expand: bool = False,
        text: bool = False,
    ) -> dict:
        from repolens.core.retrieve.search import search

        repo = repo_of(request, repo_id)
        store, rid = opened(repo)
        try:
            require_index(store, rid)
            provider = (
                embedding_provider(request) if mode in ("hybrid", "semantic") else None
            )
            result = search(
                store, rid, q, mode=mode, limit=limit, provider=provider,
                expand_graph=expand, with_text=text,
            )
            return {
                "query": q, "mode": result.mode, "channels": result.channels,
                "degraded": result.degraded,
                "hits": [
                    {
                        "chunk_id": h.chunk_id, "path": h.path,
                        "start_line": h.start_line, "end_line": h.end_line,
                        "citation": h.citation, "label": h.label,
                        "qualname": h.qualname, "n_tokens": h.n_tokens,
                        "score": h.score, "channels": h.ranks,
                        **({"text": h.text} if text else {}),
                    }
                    for h in result.hits
                ],
            }
        finally:
            store.close()

    # -- ask ----------------------------------------------------------------

    @app.post("/repos/{repo_id}/ask")
    def ask_stream(
        request: Request,
        repo_id: str,
        question: str = Body(...),
        budget: int | None = Body(None),
        hits: int = Body(30),
        mode: str = Body("hybrid"),
        expand: bool = Body(False),
        plan: str = Body("off"),
        rerank: bool = Body(False),
        model: str = Body("auto"),
    ):
        """Stream plan, then evidence, then the answer.

        Evidence goes out before the prose on purpose: the caller can show which
        files are being read while the answer is still being produced, and can
        spot a bad retrieval without waiting for an answer built on top of it.

        The prose arrives as one event rather than token by token, because the
        model interface is a blocking `complete()`. Token streaming would need a
        streaming method on the provider, which is not built.
        """
        question = (question or "").strip()
        if not question:
            raise HTTPException(400, "question must not be empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise HTTPException(400, f"question longer than {MAX_QUESTION_CHARS} chars")

        repo = repo_of(request, repo_id)
        store, rid = opened(repo)
        try:
            require_index(store, rid)
        finally:
            store.close()

        provider = embedding_provider(request)

        def frames() -> Iterator[str]:
            from repolens.core.context.budget import Budget
            from repolens.core.synth.answer import ask
            from repolens.core.synth.model import get_model

            events: queue.Queue = queue.Queue()
            box: dict = {}

            def run() -> None:
                worker = Store.open(repo.path)  # its own connection: worker thread
                try:
                    wid = worker.upsert_repo(str(repo.path))
                    box["answer"] = ask(
                        worker, wid, str(repo.path), question,
                        provider=provider, model=get_model(model),
                        budget=Budget(total=budget) if budget else None,
                        hits=hits, mode=mode, expand_graph=expand,
                        plan_mode=plan, rerank=rerank,
                        on_evidence=lambda ev: events.put(("evidence", _evidence(ev))),
                    )
                except Exception as exc:
                    box["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    worker.close()
                    events.put((None, None))

            threading.Thread(target=run, name="repolens-ask", daemon=True).start()

            yield sse.event("accepted", {"question": question, "mode": mode})
            while True:
                try:
                    name, payload = events.get(timeout=0.5)
                except queue.Empty:
                    yield sse.comment("keepalive")
                    continue
                if name is None:
                    break
                yield sse.event(name, payload)

            if "error" in box:
                yield sse.event("failed", {"error": box["error"]})
                return

            answer = box["answer"]
            if answer.plan:
                yield sse.event("plan", {"plan": answer.plan})
            yield sse.event("answer", {
                "text": answer.text,
                "citations": [
                    {"path": c.path, "start_line": c.start, "end_line": c.end,
                     "status": c.status}
                    for c in answer.validation.citations
                ],
            })
            yield sse.event("done", {
                "model": answer.model_id,
                "channels": answer.channels,
                "degraded": answer.degraded,
                "reasked": answer.reasked,
                "tokens_in": answer.tokens_in,
                "tokens_out": answer.tokens_out,
                "latency_ms": answer.latency_ms,
                "citation_precision": answer.validation.precision,
                "unsupported": answer.validation.unsupported,
                "evidence": [
                    {"citation": e.citation, "kind": e.kind, "label": e.label}
                    for e in answer.evidence
                ],
            })

        return StreamingResponse(
            frames(), media_type=sse.MEDIA_TYPE, headers=sse.HEADERS
        )

    return app


# -- shared read helpers -------------------------------------------------------


def _modules(store: Store, repo_id: int) -> list[dict]:
    rows = store.conn.execute(
        "SELECT m.id, m.name, m.path_prefix, m.role, m.summary, m.fan_in, m.fan_out, "
        "m.instability, COUNT(mm.file_id) AS files "
        "FROM modules m LEFT JOIN module_members mm ON mm.module_id = m.id "
        "WHERE m.repo_id = ? GROUP BY m.id ORDER BY files DESC",
        (repo_id,),
    ).fetchall()
    return [
        {
            "id": int(r["id"]), "name": r["name"], "path_prefix": r["path_prefix"],
            "role": r["role"], "summary": r["summary"], "files": int(r["files"]),
            "fan_in": r["fan_in"], "fan_out": r["fan_out"],
            "instability": r["instability"],
        }
        for r in rows
    ]


def _cycles(store: Store, repo_id: int) -> list[dict]:
    """Read from the persisted scc_id rather than re-running Tarjan."""
    rows = store.conn.execute(
        "SELECT fm.scc_id, f.path FROM file_metrics fm JOIN files f ON f.id = fm.file_id "
        "WHERE f.repo_id = ? AND fm.scc_id IS NOT NULL ORDER BY fm.scc_id, f.path",
        (repo_id,),
    ).fetchall()
    grouped: dict[int, list[str]] = {}
    for r in rows:
        grouped.setdefault(int(r["scc_id"]), []).append(r["path"])
    return sorted(
        ({"size": len(paths), "files": paths} for paths in grouped.values()),
        key=lambda c: -c["size"],
    )


def _externals(store: Store, repo_id: int, limit: int = 20) -> list[dict]:
    rows = store.conn.execute(
        "SELECT dst_external AS name, COUNT(*) AS n FROM edges "
        "WHERE repo_id = ? AND kind = 'depends' AND dst_external IS NOT NULL "
        "GROUP BY dst_external ORDER BY n DESC LIMIT ?",
        (repo_id, limit),
    ).fetchall()
    return [{"name": r["name"], "imports": int(r["n"])} for r in rows]


def _coverage_rollup(store: Store, repo_id: int) -> dict:
    row = store.conn.execute(
        "SELECT COUNT(*) AS files, "
        "SUM(CASE WHEN c.line_rate IS NOT NULL THEN 1 ELSE 0 END) AS measured, "
        "AVG(c.line_rate) AS mean_line_rate, "
        "SUM(CASE WHEN c.static_testers IS NULL OR c.static_testers = '[]' "
        "         THEN 1 ELSE 0 END) AS no_test_links "
        "FROM coverage c JOIN files f ON f.id = c.file_id WHERE f.repo_id = ?",
        (repo_id,),
    ).fetchone()
    if row is None or not row["files"]:
        return {"available": False}
    return {
        "available": True,
        "files": int(row["files"]),
        "measured": int(row["measured"] or 0),
        "mean_line_rate": row["mean_line_rate"],
        "files_with_no_test_links": int(row["no_test_links"] or 0),
    }


def _module_of(store: Store, repo_id: int) -> dict[int, str]:
    rows = store.conn.execute(
        "SELECT mm.file_id, m.name FROM module_members mm "
        "JOIN modules m ON m.id = mm.module_id WHERE m.repo_id = ?",
        (repo_id,),
    ).fetchall()
    return {int(r["file_id"]): r["name"] for r in rows}


def _module_neighbours(store: Store, repo_id: int, member_ids: list[int], *, out: bool):
    if not member_ids:
        return []
    owner = _module_of(store, repo_id)
    marks = ",".join("?" * len(member_ids))
    src, dst = ("src_file", "dst_file") if out else ("dst_file", "src_file")
    rows = store.conn.execute(
        f"SELECT {dst} AS other FROM edges WHERE repo_id = ? AND kind = 'depends' "
        f"AND {src} IN ({marks}) AND {dst} IS NOT NULL",
        [repo_id, *member_ids],
    ).fetchall()
    mine = set(member_ids)
    tally: dict[str, int] = {}
    for r in rows:
        other = int(r["other"])
        if other in mine:
            continue
        name = owner.get(other)
        if name:
            tally[name] = tally.get(name, 0) + 1
    return [
        {"module": name, "edges": n}
        for name, n in sorted(tally.items(), key=lambda kv: -kv[1])
    ]


def _module_graph(store: Store, repo_id: int, focus: str | None) -> dict:
    owner = _module_of(store, repo_id)
    nodes = {m["name"]: m for m in _modules(store, repo_id)}
    edges: dict[tuple[str, str], int] = {}
    for r in store.conn.execute(
        "SELECT src_file, dst_file FROM edges WHERE repo_id = ? AND kind = 'depends' "
        "AND dst_file IS NOT NULL",
        (repo_id,),
    ):
        a, b = owner.get(int(r["src_file"])), owner.get(int(r["dst_file"]))
        if a and b and a != b:
            edges[(a, b)] = edges.get((a, b), 0) + 1

    if focus:
        keep = {focus} | {b for (a, b) in edges if a == focus} | {
            a for (a, b) in edges if b == focus
        }
        nodes = {n: v for n, v in nodes.items() if n in keep}
        edges = {k: v for k, v in edges.items() if k[0] in keep and k[1] in keep}

    return {
        "scope": "module",
        "focus": focus,
        "nodes": [
            {"id": name, "label": name, "role": m["role"], "files": m["files"],
             "instability": m["instability"]}
            for name, m in nodes.items()
        ],
        "edges": [
            {"source": a, "target": b, "weight": n} for (a, b), n in edges.items()
        ],
    }


def _file_graph(store: Store, repo_id: int, focus: str | None, limit: int) -> dict:
    if focus:
        row = store.conn.execute(
            "SELECT id FROM files WHERE repo_id = ? AND path = ?", (repo_id, focus)
        ).fetchone()
        if row is None:
            raise HTTPException(404, f"not indexed: {focus}")
        centre = int(row["id"])
        ids = {centre} | {
            int(r[0])
            for r in store.conn.execute(
                "SELECT dst_file FROM edges WHERE repo_id = ? AND kind = 'depends' "
                "AND src_file = ? AND dst_file IS NOT NULL "
                "UNION SELECT src_file FROM edges WHERE repo_id = ? AND kind = 'depends' "
                "AND dst_file = ?",
                (repo_id, centre, repo_id, centre),
            )
        }
    else:
        # Highest-centrality files: an arbitrary slice of a 3,000-node graph is
        # not a useful picture, the load-bearing core is.
        ids = {
            int(r[0])
            for r in store.conn.execute(
                "SELECT fm.file_id FROM file_metrics fm JOIN files f ON f.id = fm.file_id "
                "WHERE f.repo_id = ? ORDER BY fm.pagerank DESC LIMIT ?",
                (repo_id, limit),
            )
        }
    if not ids:
        return {"scope": "file", "focus": focus, "nodes": [], "edges": []}

    marks = ",".join("?" * len(ids))
    nodes = store.conn.execute(
        f"SELECT f.id, f.path, f.lang, f.loc, f.is_test, "
        f"COALESCE(fm.pagerank, 0) AS pagerank, COALESCE(fm.fan_in, 0) AS fan_in, "
        f"COALESCE(fm.fan_out, 0) AS fan_out, fm.scc_id "
        f"FROM files f LEFT JOIN file_metrics fm ON fm.file_id = f.id "
        f"WHERE f.id IN ({marks})",
        list(ids),
    ).fetchall()
    edges = store.conn.execute(
        f"SELECT DISTINCT src_file, dst_file FROM edges WHERE repo_id = ? "
        f"AND kind = 'depends' AND src_file IN ({marks}) AND dst_file IN ({marks})",
        [repo_id, *ids, *ids],
    ).fetchall()
    by_id = {int(n["id"]): n["path"] for n in nodes}
    return {
        "scope": "file",
        "focus": focus,
        "nodes": [
            {
                "id": n["path"], "lang": n["lang"], "loc": n["loc"],
                "is_test": bool(n["is_test"]), "pagerank": n["pagerank"],
                "fan_in": n["fan_in"], "fan_out": n["fan_out"],
                "cycle": n["scc_id"],
            }
            for n in nodes
        ],
        "edges": [
            {"source": by_id[int(e["src_file"])], "target": by_id[int(e["dst_file"])]}
            for e in edges
            if int(e["src_file"]) in by_id and int(e["dst_file"]) in by_id
        ],
    }


def _evidence(evidence) -> dict:
    return {
        "budget": evidence.report.budget,
        "used": evidence.report.used,
        "by_tier": evidence.report.by_tier,
        "demoted": evidence.report.demoted,
        "dropped": evidence.report.dropped,
        "items": [
            {
                "kind": i.kind, "citation": i.citation, "path": i.path,
                "start_line": i.start_line, "end_line": i.end_line,
                "label": i.label, "n_tokens": i.n_tokens,
            }
            for i in evidence.items
        ],
    }
