"""RepoLens CLI (M1: index, inspect, lexical search)."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from repolens.core.analyze.naming import get_summarizer
from repolens.core.analyze.pipeline import analyze_repo
from repolens.core.embed.pipeline import embed_repo
from repolens.core.embed.registry import get_provider
from repolens.core.indexer.pipeline import Indexer, IndexOptions
from repolens.core.context.budget import Budget
from repolens.core.retrieve.search import MODES, search
from repolens.core.synth.answer import ask
from repolens.core.synth.model import get_model
from repolens.core.store.db import Store

console = Console()


def _open(path: str) -> tuple[Store, int, Path]:
    root = Path(path).resolve()
    if not root.is_dir():
        console.print(f"[red]not a directory:[/] {root}")
        raise SystemExit(2)
    store = Store.open(root)
    return store, store.upsert_repo(str(root)), root


# -- commands -----------------------------------------------------------------


def cmd_index(args) -> int:
    store, _, root = _open(args.path)
    indexer = Indexer(
        root,
        store,
        IndexOptions(
            force=args.force,
            rehash=args.rehash,
            include_generated=args.include_generated,
            workers=args.workers,
        ),
    )
    with Progress(
        TextColumn("[bold blue]indexing"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        TextColumn("[dim]{task.fields[file]}"),
        console=console,
        transient=True,
    ) as bar:
        task = bar.add_task("index", total=1, file="")

        def on_progress(done: int, total: int, path: str) -> None:
            bar.update(task, completed=done, total=max(total, 1), file=path[-48:])

        stats = indexer.run(on_progress)

    console.print(f"[green]indexed[/] {root}")
    console.print(f"  {stats.line()}")
    if stats.skipped:
        console.print(f"  [dim]{stats.skipped} skipped (binary or generated)[/]")
    if args.analyze:
        _run_analyze(store, store.upsert_repo(str(root)), root, args.summarizer)
    if args.embed:
        _run_embed(store, store.upsert_repo(str(root)), args.provider)
    store.close()
    return 0


def _run_analyze(store, repo_id, root, summarizer_name):
    with console.status("[bold blue]analysing") as status:
        result = analyze_repo(
            store, repo_id, root,
            summarizer=get_summarizer(summarizer_name),
            progress=lambda label: status.update(f"[bold blue]{label}"),
        )
    console.print(f"[green]analysed[/] [dim]{result.resolution.line()}[/]")
    console.print(f"  {result.line()}")
    return result


def _run_embed(store: Store, repo_id: int, provider_name: str) -> None:
    provider = get_provider(provider_name)
    with Progress(
        TextColumn("[bold blue]embedding"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as bar:
        task = bar.add_task("embed", total=1)
        stats = embed_repo(
            store, repo_id, provider,
            lambda done, total: bar.update(task, completed=done, total=max(total, 1)),
        )
    console.print(f"[green]embedded[/] [dim]{provider.model_id} ({provider.dim}d)[/]")
    console.print(f"  {stats.line()}")


def cmd_embed(args) -> int:
    store, repo_id, _ = _open(args.path)
    if not store.counts(repo_id)["chunks"]:
        console.print("[yellow]nothing indexed yet — run `repolens index` first[/]")
        return 1
    _run_embed(store, repo_id, args.provider)
    store.close()
    return 0


def cmd_search(args) -> int:
    store, repo_id, _ = _open(args.path)
    provider = None
    if args.mode in ("hybrid", "semantic"):
        try:
            provider = get_provider(args.provider)
        except Exception as exc:
            console.print(f"[yellow]semantic channel unavailable:[/] {exc}")

    result = search(
        store, repo_id, args.query, mode=args.mode, limit=args.limit,
        provider=provider, with_text=args.show,
    )
    if result.degraded:
        console.print(f"[yellow]{result.degraded}[/]")
    if not result.hits:
        console.print("[yellow]no results[/]")
        return 1

    console.print(
        "[dim]" + " · ".join(f"{k}:{v}" for k, v in result.channels.items()) + "[/]"
    )
    for i, hit in enumerate(result.hits, 1):
        channels = ",".join(f"{k.split('_')[0]}#{v}" for k, v in sorted(hit.ranks.items()))
        console.print(
            f"[bold]{i:2}.[/] {hit.citation}  [cyan]{hit.label[:40]}[/] "
            f"[dim]{hit.score:.4f} ({channels})[/]"
        )
        if args.show and hit.text:
            snippet = "\n".join(hit.text.split("\n")[: args.show])
            console.print(f"[dim]{snippet}[/]")
    store.close()
    return 0


def cmd_stats(args) -> int:
    store, repo_id, root = _open(args.path)
    counts = store.counts(repo_id)
    if not counts["files"]:
        console.print("[yellow]nothing indexed yet — run `repolens index`[/]")
        return 1
    console.print(f"[bold]{root}[/]")
    console.print(
        f"  {counts['files']} files · {counts['symbols']} symbols · "
        f"{counts['chunks']} chunks · {counts['edges']} import edges"
    )
    table = Table(box=None, pad_edge=False)
    table.add_column("language")
    table.add_column("files", justify="right")
    table.add_column("LOC", justify="right")
    for lang, n, loc in store.language_breakdown(repo_id)[:15]:
        table.add_row(lang, str(n), f"{loc:,}")
    console.print(table)
    store.close()
    return 0


def cmd_show(args) -> int:
    store, repo_id, _ = _open(args.path)
    row = store.conn.execute(
        "SELECT id, lang, loc, parse_ok, is_test FROM files WHERE repo_id=? AND path=?",
        (repo_id, args.file),
    ).fetchone()
    if row is None:
        console.print(f"[red]not indexed:[/] {args.file}")
        return 1
    console.print(
        f"[bold]{args.file}[/] [dim]{row['lang']} · {row['loc']} LOC · "
        f"parse_ok={bool(row['parse_ok'])} · test={bool(row['is_test'])}[/]"
    )

    table = Table("kind", "symbol", "lines", "signature", box=None, pad_edge=False)
    for s in store.conn.execute(
        "SELECT kind, qualname, start_line, end_line, signature FROM symbols "
        "WHERE file_id=? ORDER BY ord",
        (row["id"],),
    ):
        table.add_row(
            s["kind"], s["qualname"], f"{s['start_line']}-{s['end_line']}",
            (s["signature"] or "")[:70],
        )
    console.print(table)

    table = Table("chunk", "lines", "tokens", box=None, pad_edge=False)
    for c in store.conn.execute(
        "SELECT label, start_line, end_line, n_tokens FROM chunks "
        "WHERE file_id=? ORDER BY ord",
        (row["id"],),
    ):
        table.add_row(
            c["label"], f"{c['start_line']}-{c['end_line']}", str(c["n_tokens"])
        )
    console.print(table)
    store.close()
    return 0


def cmd_grep(args) -> int:
    """Lexical search only. Hybrid retrieval arrives in M2; this exists to
    prove the two FTS indexes are being maintained correctly."""
    store, repo_id, _ = _open(args.path)
    q = _fts_query(args.query)
    if not q:
        console.print("[yellow]empty query[/]")
        return 1

    console.print("[bold]symbols[/]")
    for r in store.conn.execute(
        "SELECT f.path, s.qualname, s.kind, s.start_line, bm25(fts_symbols) rank "
        "FROM fts_symbols JOIN symbols s ON s.id = fts_symbols.rowid "
        "JOIN files f ON f.id = s.file_id "
        "WHERE fts_symbols MATCH ? AND f.repo_id = ? ORDER BY rank LIMIT ?",
        (q, repo_id, args.limit),
    ):
        console.print(f"  {r['path']}:{r['start_line']}  [cyan]{r['qualname']}[/] "
                      f"[dim]{r['kind']}[/]")

    console.print("[bold]chunks[/]")
    for r in store.conn.execute(
        "SELECT f.path, c.label, c.start_line, c.end_line, bm25(fts_chunks) rank "
        "FROM fts_chunks JOIN chunks c ON c.id = fts_chunks.rowid "
        "JOIN files f ON f.id = c.file_id "
        "WHERE fts_chunks MATCH ? AND f.repo_id = ? ORDER BY rank LIMIT ?",
        (q, repo_id, args.limit),
    ):
        console.print(f"  {r['path']}:{r['start_line']}-{r['end_line']}  "
                      f"[dim]{r['label']}[/]")
    store.close()
    return 0


def _fts_query(raw: str) -> str:
    """Quote every term so user input can never be read as FTS5 syntax."""
    terms = re.findall(r"[A-Za-z0-9_$]+", raw)
    return " ".join(f'"{t}"' for t in terms)


def cmd_eval_run(args) -> int:
    from repolens.evals import runner

    provider = None
    if set(args.modes) & {"semantic", "hybrid"}:
        try:
            provider = get_provider(args.provider)
        except Exception as exc:
            console.print(f"[yellow]semantic modes skipped:[/] {exc}")

    result = runner.run(
        Path(args.cases), Path(args.repo), tag=args.tag,
        modes=tuple(args.modes), provider=provider, limit=args.limit,
    )
    if result.meta["warning"]:
        console.print(f"[yellow]warning:[/] {result.meta['warning']}")

    table = Table("mode", "recall@5", "recall@10", "MRR", "prec@10", "found@10",
                  "ms", box=None, pad_edge=False)
    for mode in ("lexical", "semantic", "hybrid"):
        agg = result.by_mode.get(mode)
        if not agg:
            continue
        table.add_row(
            mode, f"{agg['recall_at_5']:.3f}", f"{agg['recall_at_10']:.3f}",
            f"{agg['mrr']:.3f}", f"{agg['precision_at_10']:.3f}",
            f"{agg['found_at_10']:.0%}", f"{agg['latency_ms']:.1f}",
        )
    console.print(table)

    if args.per_case:
        detail = Table("case", "mode", "MRR", "rank", "top file", box=None, pad_edge=False)
        for c in result.cases:
            if c.mode != args.per_case:
                continue
            detail.add_row(
                c.case_id, c.mode, f"{c.mrr:.3f}",
                str(c.first_hit_rank or "—"),
                c.top_files[0] if c.top_files else "—",
            )
        console.print(detail)

    path = runner.save(result)
    console.print(f"[green]wrote[/] {path}")
    return 0


def cmd_eval_answers(args) -> int:
    from repolens.evals import answers as A

    provider = None
    try:
        provider = get_provider(args.provider)
    except Exception:
        pass

    if args.replay:
        model = A.CachingModel.replay(Path(args.cache_dir), args.model_id)
        console.print(f"[dim]replaying recorded replies for {model.model_id}[/]")
    else:
        inner = get_model(args.model)
        model = inner if args.no_cache else A.CachingModel(inner, Path(args.cache_dir))
        if inner.model_id.startswith("echo"):
            console.print(
                "[yellow]deterministic stand-in model[/] — this is the floor a real "
                "model has to beat, not a measurement of one."
            )

    result = A.run(
        Path(args.cases), Path(args.repo), tag=args.tag, model=model, provider=provider,
        plan_mode=args.plan, rerank=args.rerank,
        budget=Budget(total=args.budget) if args.budget else None,
        hits=args.hits, only=args.only,
    )
    if result.meta["warning"]:
        console.print(f"[yellow]warning:[/] {result.meta['warning']}")

    table = Table("case", "pass", "facts", "claims", "files", "cite", "tokens in",
                  box=None, pad_edge=False)

    def pct(v):
        return "-" if v is None else f"{v:.2f}"

    for sc in result.scores:
        mark = "[green]ok[/]" if sc.passed else "[red]FAIL[/]"
        table.add_row(sc.case_id, mark, pct(sc.fact_recall), pct(sc.claim_support),
                      pct(sc.file_recall), f"{sc.citation_precision:.2f}",
                      f"{sc.tokens_in:,}")
    console.print(table)
    for sc in result.scores:
        for failure in sc.failures:
            console.print(f"  [red]{sc.case_id}[/] {failure}", markup=True, highlight=False)

    a = result.aggregate
    ran = a["n_cases"] - a["n_errors"]
    console.print(
        f"\n[bold]{round(a['pass_rate'] * ran)}/{ran} pass[/]"
        + (f" [yellow]({a['n_errors']} of {a['n_cases']} cases could not run — "
           f"not counted either way)[/]" if a["n_errors"] else f" ({a['n_cases']} cases)")
        + " · "
        f"fact recall {pct(a.get('fact_recall'))} · "
        f"claim support {pct(a.get('claim_support'))} "
        f"[dim]({a.get('claims_checked', 0)} claims)[/] · "
        f"{a.get('unsupported_total', 0):.0f} unsupported citations"
    )
    if result.meta.get("model_calls") is not None:
        console.print(f"[dim]{result.meta['model_calls']} model call(s), "
                      f"{result.meta['cache_hits']} replayed from cache[/]")
    if not args.no_save:
        console.print(f"[dim]saved {A.save(result)}[/]")
    return 0 if a["n_errors"] == 0 else 2


def cmd_eval_gate(args) -> int:
    from repolens.evals import answers as A
    from repolens.evals import fixtures
    from repolens.evals import gate as G
    from repolens.evals.runner import check_fixture, load_cases

    repo = Path(args.repo)
    answers_cases = Path(args.answers_cases)
    fixture, _ = load_cases(answers_cases)
    if not repo.is_dir():
        console.print(f"[red]no fixture at {repo}[/] — run `repolens eval prepare`")
        return G.STALE
    if (warning := check_fixture(repo, fixture)):
        console.print(f"[red]{warning}[/]")
        return G.STALE
    try:
        provider = get_provider(args.provider)
    except Exception as exc:  # a missing embedding model must not read as a code failure
        console.print(f"[red]embedding provider {args.provider!r} unavailable:[/] {exc}")
        return G.STALE

    current: dict = {"fixture_ref": str(fixture.get("ref")), "provider": provider.model_id}
    suites = set(args.suites)
    with console.status("[bold blue]running suites"):
        if "retrieval" in suites:
            current["retrieval"] = G.retrieval_snapshot(
                [Path(c) for c in args.retrieval_cases], repo, provider)
        if "routes" in suites:
            current["routes"] = G.routes_snapshot([Path(c) for c in args.routes_cases], repo)
        if "answers" in suites:
            try:
                model = A.CachingModel.replay(Path(args.cache_dir), args.model_id)
            except FileNotFoundError as exc:
                console.print(f"[yellow]no recorded replies:[/] {exc}")
            else:
                current["answers"] = G.answers_snapshot(
                    answers_cases, repo, model, provider, plan_mode=args.plan,
                    budget=Budget(total=args.budget))

    if args.update_baseline:
        errors = [c for c, v in current.get("answers", {}).get("cases", {}).items() if v["error"]]
        if errors:
            console.print(f"[red]refusing to record a baseline:[/] {len(errors)} answer case(s) "
                          f"could not replay ({', '.join(errors[:3])}); re-record them first")
            return G.STALE
        console.print(f"[green]baseline written[/] {G.write_baseline(current, Path(args.baseline))}")
        return G.OK

    try:
        baseline = G.read_baseline(Path(args.baseline))
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/]")
        return G.STALE
    # Only judge the suites that were asked for.
    baseline = {k: v for k, v in baseline.items()
                if k not in ("retrieval", "routes", "answers") or k in suites}
    verdict = G.compare(baseline, current, G.load_rules(Path(args.rules)))

    table = Table("suite", "metric", "before", "after", "delta", box=None, pad_edge=False)
    for row in verdict.rows:
        d = row.delta
        arrow = "" if d is None else ("[green]+[/]" if d > 1e-9 else "[red]-[/]" if d < -1e-9 else " ")
        fmt = lambda v: "-" if v is None else f"{v:.3f}"
        table.add_row(row.suite, row.metric, fmt(row.before), fmt(row.after),
                      "-" if d is None else f"{arrow}{abs(d):.3f}")
    console.print(table)
    style = {"regression": "red", "stale": "yellow", "improvement": "green", "info": "dim"}
    for f in sorted(verdict.findings, key=lambda f: ("regression", "stale", "improvement", "info").index(f.level)):
        console.print(f"[{style[f.level]}]{f.level:11s}[/] {f.suite}: ", end="")
        console.print(f.message, markup=False, highlight=False)
    label = {G.OK: "[green]gate passed[/]", G.REGRESSION: "[red]REGRESSION[/]",
             G.STALE: "[yellow]STALE — the gate cannot judge (not a code failure)[/]"}[verdict.code]
    console.print(f"\n{label}")
    return verdict.code


def cmd_eval_generate(args) -> int:
    import yaml

    from repolens.evals import generate as G
    from repolens.evals.runner import load_cases

    repo = Path(args.repo)
    fixture, _ = load_cases(Path(args.fixture_from))
    fixture = {k: v for k, v in fixture.items() if k != "coverage_report"}
    outputs = {
        Path(args.symbols_out): G.symbol_cases(repo, args.src, limit=args.symbols),
        Path(args.graph_out): G.graph_cases(repo, args.src, importers=args.importers,
                                            imports=args.imports),
    }
    for path, cases in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(G.HEADER + yaml.safe_dump(
            {"fixture": fixture, "cases": cases}, sort_keys=False, width=100))
        console.print(f"[green]wrote[/] {path} [dim]({len(cases)} cases)[/]")
    return 0


def cmd_eval_routes(args) -> int:
    from repolens.evals import routes as R

    result = R.run([Path(c) for c in args.cases], Path(args.repo), tag=args.tag)
    table = Table("case", "pass", "intent", "precision", "recall", box=None, pad_edge=False)
    for sc in result.scores:
        table.add_row(sc.case_id, "[green]ok[/]" if sc.passed else "[red]FAIL[/]", sc.intent,
                      "-" if sc.precision is None else f"{sc.precision:.2f}",
                      "-" if sc.recall is None else f"{sc.recall:.2f}")
    console.print(table)
    for sc in result.scores:
        for failure in sc.failures:
            console.print(f"  [red]{sc.case_id}[/] {failure}", highlight=False)
    a = result.aggregate
    console.print(f"\n[bold]{round(a['pass_rate'] * a['n_cases'])}/{a['n_cases']} pass[/]"
                  + (f" · set precision {a['set_precision']:.3f} · recall {a['set_recall']:.3f}"
                     if "set_precision" in a else ""))
    if not args.no_save:
        console.print(f"[dim]saved {R.save(result)}[/]")
    return 0 if a["pass_rate"] == 1.0 else 1


def cmd_eval_prepare(args) -> int:
    from repolens.evals import fixtures
    from repolens.evals.runner import load_cases

    fixture, _ = load_cases(Path(args.cases))
    try:
        with console.status("[bold blue]preparing fixture") as status:
            root = fixtures.prepare(fixture, Path(args.dest), provider=args.provider,
                                    progress=lambda m: status.update(f"[bold blue]{m}"))
    except fixtures.FixtureError as exc:
        console.print(f"[red]{exc}[/]")
        return 1
    console.print(f"[green]fixture ready[/] {root}")
    return 0


def cmd_eval_answers_compare(args) -> int:
    from repolens.evals import answers as A

    before, after = A.load(args.before), A.load(args.after)
    d = A.diff(before, after)
    console.print(f"[bold]{args.before} -> {args.after}[/]")
    table = Table("metric", "before", "after", "delta", box=None, pad_edge=False)
    for name, v in d["metrics"].items():
        if v["delta"] is None:
            continue
        arrow = "[green]+[/]" if v["delta"] > 1e-9 else ("[red]-[/]" if v["delta"] < -1e-9 else " ")
        table.add_row(name, f"{v['before']:.3f}", f"{v['after']:.3f}",
                      f"{arrow}{abs(v['delta']):.3f}")
    console.print(table)
    p_text = "no case changed" if d["p_sign"] is None else f"sign test p={d['p_sign']:.2f}"
    console.print(
        f"paired cases {d['paired']}: [green]{d['improved']} improved[/] · "
        f"[red]{d['regressed']} regressed[/] · {d['unchanged']} unchanged · {p_text}"
        + ("  [yellow](too few cases to tell a change from noise)[/]"
           if d["p_sign"] is not None and d["p_sign"] > 0.05 else ""))
    if d["flipped"]:
        console.print("[bold]cases that changed outcome[/]")
        for f in d["flipped"]:
            colour, word = ("green", "now passes") if f["after"] else ("red", "now fails")
            console.print(f"  [{colour}]{word}[/] {f['case_id']}")
            for failure in f["failures"]:
                console.print(f"      {failure}", highlight=False, markup=False)
    else:
        console.print("[dim]no case changed outcome[/]")
    return 0


def cmd_eval_compare(args) -> int:
    from repolens.evals import runner

    before, after = runner.load_run(args.before), runner.load_run(args.after)
    d = runner.diff(before, after, args.mode)
    console.print(f"[bold]{args.before} -> {args.after}[/] [dim]({args.mode})[/]")
    table = Table("metric", "before", "after", "delta", box=None, pad_edge=False)
    for name, v in d["metrics"].items():
        arrow = "[green]+[/]" if v["delta"] > 1e-9 else ("[red]-[/]" if v["delta"] < -1e-9 else " ")
        table.add_row(name, f"{v['before']:.3f}", f"{v['after']:.3f}",
                      f"{arrow}{abs(v['delta']):.3f}")
    console.print(table)

    if d["moved"]:
        console.print("[bold]cases that moved[/] [dim](by MRR)[/]")
        for m in d["moved"]:
            colour = "red" if m["delta"] < 0 else "green"
            console.print(
                f"  [{colour}]{m['delta']:+.3f}[/] {m['case_id']} "
                f"[dim]{m['before']:.3f} -> {m['after']:.3f}[/]"
            )
    else:
        console.print("[dim]no case changed[/]")
    return 0


def cmd_coverage(args) -> int:
    from repolens.core.analyze import coverage as CV

    store, repo_id, root = _open(args.path)
    if not store.counts(repo_id)["files"]:
        console.print("[yellow]nothing indexed yet — run `repolens index`[/]")
        return 1

    report = Path(args.report) if args.report else None
    if args.run:
        console.print("[yellow]running this repository's test suite under coverage.py "
                      "— this executes its code[/]")
        try:
            with console.status("[bold blue]running tests"):
                report = CV.run_tests(root)
        except (RuntimeError, OSError) as exc:
            console.print(f"[red]{exc}[/]")
            return 1
        console.print(f"[green]wrote[/] {report}")

    # Static links need the import graph; analyse first if that never ran.
    result = _run_analyze(store, repo_id, root, "heuristic")
    if report is not None:
        try:
            console.print(f"[green]ingested[/] {CV.ingest(store, repo_id, root, report).line()}")
        except (ValueError, OSError) as exc:
            console.print(f"[red]could not read {report}:[/] {exc}")
            return 1
    elif result.dynamic is not None:
        console.print(f"[green]found a report[/] {result.dynamic.line()}")
    else:
        console.print("[dim]no coverage report found — static links only "
                      "(pass --report, or --run to generate one)[/]")

    rows = CV.risk_report(store, repo_id, prefix=args.prefix, limit=None)
    untested, partial = CV.split(rows)
    console.print(f"\nstatic: {result.coverage.line()}")
    dynamic = CV.has_dynamic(store, repo_id)
    console.print(f"[bold]{len(untested)} of {len(rows)}[/] source files"
                  + (f" under {args.prefix}" if args.prefix else "") + " untested"
                  + (" [dim](0% of lines; or no report row and no test link)[/]"
                     if dynamic else " [dim](no test imports them)[/]"))
    agree = CV.agreement(store, repo_id)
    if agree:
        console.print(f"[dim]static vs measured: {agree.line()}[/]")

    def table_of(items):
        table = Table(box=None, pad_edge=False)
        table.add_column("file", overflow="fold")
        table.add_column("module")
        table.add_column("rank")
        table.add_column("in")
        table.add_column("status", overflow="fold")
        for r in items:
            table.add_row(r.path, r.module or "-", f"{r.pagerank:.5f}", str(r.fan_in), r.status)
        return table

    if untested:
        console.print("\n[bold]untested[/] [dim](most central first)[/]")
        console.print(table_of(untested[: args.limit]))
    if partial:
        console.print("\n[bold]partially covered[/] [dim](centrality x uncovered share)[/]")
        console.print(table_of(partial[: min(args.limit, 8)]))
    store.close()
    return 0


def cmd_map(args) -> int:
    store, repo_id, root = _open(args.path)
    if not store.counts(repo_id)["files"]:
        console.print("[yellow]nothing indexed yet — run `repolens index`[/]")
        return 1
    result = _run_analyze(store, repo_id, root, args.summarizer)
    paths = result.paths

    console.print()
    table = Table("module", "role", "files", "I", "in", "out", box=None, pad_edge=False)
    for mod in result.inference.modules[: args.limit]:
        table.add_row(
            mod.name, mod.role, str(len(mod.members)),
            f"{mod.instability:.2f}", str(mod.fan_in), str(mod.fan_out),
        )
    console.print(table)

    if args.verbose:
        for mod in result.inference.modules[: args.limit]:
            console.print(f"\n[bold cyan]{mod.name}[/] [dim]{mod.path_prefix}[/]")
            console.print(f"  {mod.summary}")

    console.print("\n[bold]most depended upon[/]")
    ranked = sorted(result.metrics.pagerank.items(), key=lambda kv: -kv[1])[:8]
    for fid, rank in ranked:
        console.print(
            f"  {paths.get(fid, '?'):55} [dim]rank {rank:.4f} · "
            f"{result.metrics.fan_in.get(fid, 0)} importers[/]"
        )

    if result.inference.cross_cutting:
        console.print("\n[bold]dependency clusters that span modules[/] "
                      "[dim](invisible in the directory tree)[/]")
        for cc in result.inference.cross_cutting[:5]:
            console.print(f"  {cc.size} files across {len(cc.modules)} modules: "
                          f"[cyan]{', '.join(cc.modules[:5])}[/]")

    if result.metrics.cycles:
        console.print("\n[bold]import cycles[/]")
        for cycle in result.metrics.cycles[:5]:
            sample = ", ".join(paths.get(f, "?").rsplit("/", 1)[-1] for f in cycle[:4])
            console.print(f"  {len(cycle)} files: [dim]{sample}"
                          f"{', …' if len(cycle) > 4 else ''}[/]")
    store.close()
    return 0


def cmd_deps(args) -> int:
    store, repo_id, _ = _open(args.path)
    row = store.conn.execute(
        "SELECT id FROM files WHERE repo_id = ? AND path = ?", (repo_id, args.file)
    ).fetchone()
    if row is None:
        console.print(f"[red]not indexed:[/] {args.file}")
        return 1
    fid = int(row["id"])

    metric = store.conn.execute(
        "SELECT pagerank, fan_in, fan_out FROM file_metrics WHERE file_id = ?", (fid,)
    ).fetchone()
    if metric is None:
        console.print("[yellow]no graph yet — run `repolens map` first[/]")
        return 1
    console.print(
        f"[bold]{args.file}[/] [dim]rank {metric['pagerank']:.5f} · "
        f"{metric['fan_in']} importers · {metric['fan_out']} dependencies[/]"
    )

    console.print("\n[bold]imports[/]")
    for r in store.conn.execute(
        "SELECT DISTINCT f.path, e.module FROM edges e JOIN files f ON f.id = e.dst_file "
        "WHERE e.src_file = ? AND e.kind = 'depends' ORDER BY f.path LIMIT ?",
        (fid, args.limit),
    ):
        console.print(f"  -> {r['path']} [dim]{r['module']}[/]")

    console.print("\n[bold]imported by[/]")
    for r in store.conn.execute(
        "SELECT DISTINCT f.path FROM edges e JOIN files f ON f.id = e.src_file "
        "WHERE e.dst_file = ? AND e.kind = 'depends' ORDER BY f.path LIMIT ?",
        (fid, args.limit),
    ):
        console.print(f"  <- {r['path']}")

    externals = store.conn.execute(
        "SELECT DISTINCT dst_external FROM edges WHERE src_file = ? "
        "AND kind = 'depends' AND dst_external IS NOT NULL ORDER BY dst_external",
        (fid,),
    ).fetchall()
    if externals:
        console.print("\n[bold]external[/]  [dim]"
                      + ", ".join(r[0] for r in externals[:20]) + "[/]")
    store.close()
    return 0


def cmd_ask(args) -> int:
    store, repo_id, root = _open(args.path)
    provider = None
    try:
        provider = get_provider(args.provider)
    except Exception as exc:
        console.print(f"[yellow]semantic channel unavailable:[/] {exc}")

    try:
        model = get_model(args.model)
    except RuntimeError as exc:
        # Naming a provider that is not configured is a user error, not a crash.
        console.print(f"[red]model {args.model!r} is unavailable:[/] {exc}")
        console.print("[dim]set the key in .env, or pass --model echo to run "
                      "retrieval and citation checking without a model[/]")
        return 2
    if model.model_id.startswith("echo"):
        console.print(
            "[yellow]no language model configured[/] — using the deterministic "
            "stand-in. Retrieval, packing and citation checking are real; the "
            "prose is not. Set a provider key in .env for real answers."
        )

    # The evidence set is captured through the hook rather than read off the
    # answer, so a model outage still shows what retrieval found instead of
    # throwing the work away with a traceback.
    captured: list = []
    try:
        with console.status("[bold blue]retrieving and answering"):
            answer = ask(
                store, repo_id, str(root), args.question, provider=provider,
                model=model,
                budget=Budget(total=args.budget) if args.budget else None,
                hits=args.hits, expand_graph=args.expand,
                plan_mode=args.plan, rerank=args.rerank,
                on_evidence=captured.append,
            )
    except Exception as exc:
        console.print(f"[red]the model call failed:[/] {type(exc).__name__}: {exc}")
        if captured:
            evidence = captured[-1]
            console.print(f"[dim]{evidence.report.line()}[/]")
            console.print("[bold]retrieved anyway[/] [dim]"
                          "(the question went unanswered, not unresearched)[/]")
            for item in evidence.items[: args.limit]:
                if item.citation:
                    console.print(f"  {item.citation}  [dim]{item.kind}[/]")
        store.close()
        return 2

    console.print()
    # markup=False: citations are [path:start-end], which rich would otherwise
    # parse as style tags and silently swallow.
    console.print(answer.text, markup=False, highlight=False)
    console.print()

    if answer.evidence:
        console.print("[bold]evidence[/]")
        for ev in answer.evidence[: args.limit]:
            mark = "~" if ev.kind == "skeleton" else " "
            console.print(f" {mark} {ev.citation}  [dim]{ev.label[:40]}[/]")

    bad = C_unsupported(answer)
    if bad:
        console.print(f"\n[red]unsupported citations stripped:[/] {', '.join(bad)}")
    if answer.degraded:
        console.print(f"[yellow]{answer.degraded}[/]")

    console.print(f"\n[dim]{answer.evidence_set.report.line()}[/]")
    if answer.plan:
        console.print(f"[dim]plan: {answer.plan}[/]")
    if answer.rerank:
        console.print(f"[dim]{answer.rerank}[/]")
    console.print(f"[dim]{answer.line()}[/]")
    store.close()
    return 0


def C_unsupported(answer):
    from repolens.core.synth.citations import unsupported_paths

    return unsupported_paths(answer.validation)


def cmd_serve(args) -> int:
    try:
        import uvicorn
    except ImportError:
        console.print("[red]the API needs extra packages:[/] "
                      "pip install 'repolens[api]'")
        return 1
    from repolens.api.app import create_app

    root = Path(args.root).resolve() if args.root else None
    app = create_app(root=root)
    console.print(f"[green]serving[/] http://{args.host}:{args.port}  "
                  f"[dim]interactive docs at /docs[/]")
    if root:
        console.print(f"  [dim]paths confined to {root}[/]")
    else:
        console.print("  [yellow]no --root given: any directory this user can read "
                      "may be indexed and served[/]")
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


# -- entry point --------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="repolens", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("index", help="build or refresh the index")
    i.add_argument("path", nargs="?", default=".")
    i.add_argument("--force", action="store_true", help="re-parse every file")
    i.add_argument("--rehash", action="store_true", help="skip the stat fast-path")
    i.add_argument("--include-generated", action="store_true")
    i.add_argument("--workers", type=int, default=8)
    i.add_argument("--embed", action="store_true", help="also build embeddings")
    i.add_argument("--provider", default="auto")
    i.add_argument("--analyze", action="store_true",
                   help="also resolve imports and infer modules")
    i.add_argument("--summarizer", default="auto")
    i.set_defaults(func=cmd_index)

    cv = sub.add_parser("coverage", help="what is untested, ranked by how central it is")
    cv.add_argument("path", nargs="?", default=".")
    cv.add_argument("--report", metavar="FILE", help="Cobertura XML or lcov report")
    cv.add_argument("--run", action="store_true",
                    help="run the repo's tests under coverage.py (executes its code)")
    cv.add_argument("--prefix", help="limit to a directory")
    cv.add_argument("--limit", type=int, default=15)
    cv.set_defaults(func=cmd_coverage)

    mp = sub.add_parser("map", help="module map, centrality and coupling")
    mp.add_argument("path", nargs="?", default=".")
    mp.add_argument("--limit", type=int, default=20)
    mp.add_argument("--verbose", "-v", action="store_true", help="show summaries")
    mp.add_argument("--summarizer", default="auto", help="auto | anthropic | heuristic")
    mp.set_defaults(func=cmd_map)

    dp = sub.add_parser("deps", help="what one file depends on, and what needs it")
    dp.add_argument("file")
    dp.add_argument("path", nargs="?", default=".")
    dp.add_argument("--limit", type=int, default=25)
    dp.set_defaults(func=cmd_deps)

    e = sub.add_parser("embed", help="build embeddings for the indexed chunks")
    e.add_argument("path", nargs="?", default=".")
    e.add_argument("--provider", default="auto", help="auto | voyage | static | hashing")
    e.set_defaults(func=cmd_embed)

    se = sub.add_parser("search", help="hybrid search over the index")
    se.add_argument("query")
    se.add_argument("path", nargs="?", default=".")
    se.add_argument("--mode", choices=MODES, default="hybrid")
    se.add_argument("--limit", type=int, default=10)
    se.add_argument("--provider", default="auto")
    se.add_argument("--show", type=int, metavar="LINES", help="preview N lines per hit")
    se.set_defaults(func=cmd_search)

    ak = sub.add_parser("ask", help="answer a question with cited evidence")
    ak.add_argument("question")
    ak.add_argument("path", nargs="?", default=".")
    ak.add_argument("--model", default="auto", help="auto | anthropic | gemini | echo")
    ak.add_argument("--plan", default="rules", choices=["off", "rules", "llm"],
                    help="route by question shape: rules (regex), llm (+ model "
                         "classifier for unmatched), off")
    ak.add_argument("--rerank", action="store_true",
                    help="regrade the top 50 candidates with one model call")
    ak.add_argument("--provider", default="auto")
    ak.add_argument("--budget", type=int, help="context token budget")
    ak.add_argument("--hits", type=int, default=30, help="candidates to pack from")
    ak.add_argument("--limit", type=int, default=12, help="evidence lines to print")
    ak.add_argument("--expand", action="store_true",
                    help="also retrieve one-hop import neighbours")
    ak.set_defaults(func=cmd_ask)

    ev = sub.add_parser("eval", help="retrieval regression suite")
    ev_sub = ev.add_subparsers(dest="eval_cmd", required=True)

    er = ev_sub.add_parser("run", help="score every case against a fixture repo")
    er.add_argument("--cases", default="evals/cases/flask.yaml")
    er.add_argument("--repo", required=True, help="path to the pinned fixture repo")
    er.add_argument("--tag", default="run")
    er.add_argument("--modes", nargs="+", default=["lexical", "semantic", "hybrid"],
                    choices=list(MODES))
    er.add_argument("--provider", default="auto")
    er.add_argument("--limit", type=int, default=10)
    er.add_argument("--per-case", metavar="MODE", help="print per-case detail for MODE")
    er.set_defaults(func=cmd_eval_run)

    ea = ev_sub.add_parser("answers", help="score answer correctness (not just citations)")
    ea.add_argument("--cases", default="evals/cases/flask_answers.yaml")
    ea.add_argument("--repo", required=True)
    ea.add_argument("--tag", default="answers")
    ea.add_argument("--model", default="auto", help="auto | anthropic | gemini | echo")
    ea.add_argument("--provider", default="auto")
    ea.add_argument("--plan", default="off", choices=["off", "rules", "llm"])
    ea.add_argument("--rerank", action="store_true")
    ea.add_argument("--budget", type=int, default=None, help="context tokens (default: model window)")
    ea.add_argument("--hits", type=int, default=30)
    ea.add_argument("--only", nargs="+", metavar="CASE", help="run just these case ids")
    ea.add_argument("--cache-dir", default="evals/cache",
                    help="replies are recorded here, keyed by the full prompt")
    ea.add_argument("--no-cache", action="store_true", help="always call the model")
    ea.add_argument("--replay", action="store_true",
                    help="no model calls: score from recorded replies only (CI-safe)")
    ea.add_argument("--model-id", default=None, help="with --replay: which recorded model")
    ea.add_argument("--no-save", action="store_true")
    ea.set_defaults(func=cmd_eval_answers)

    gt = ev_sub.add_parser("gate", help="CI gate: compare against the committed baseline")
    gt.add_argument("--repo", default=".eval-fixtures/flask")
    gt.add_argument("--baseline", default="evals/baseline.json")
    gt.add_argument("--rules", default="evals/gate.yaml")
    gt.add_argument("--provider", default="static",
                    help="embedding provider; not 'auto', so a missing model fails loudly")
    gt.add_argument("--suites", nargs="+", default=["retrieval", "routes", "answers"],
                    choices=["retrieval", "routes", "answers"])
    gt.add_argument("--retrieval-cases", nargs="+",
                    default=["evals/cases/flask.yaml", "evals/cases/flask_symbols.yaml"])
    gt.add_argument("--routes-cases", nargs="+",
                    default=["evals/cases/flask_routes_generated.yaml",
                             "evals/cases/flask_routes.yaml"])
    gt.add_argument("--answers-cases", default="evals/cases/flask_answers.yaml")
    gt.add_argument("--cache-dir", default="evals/cache")
    gt.add_argument("--model-id", default=None, help="which recorded model to replay")
    gt.add_argument("--plan", default="rules", choices=["off", "rules", "llm"])
    gt.add_argument("--budget", type=int, default=12000)
    gt.add_argument("--update-baseline", action="store_true",
                    help="record the current results as the new bar (review the diff)")
    gt.set_defaults(func=cmd_eval_gate)

    eg = ev_sub.add_parser("generate", help="generate cases with ground truth from `ast`")
    eg.add_argument("--repo", required=True)
    eg.add_argument("--src", default="src", help="source root holding the package")
    eg.add_argument("--fixture-from", default="evals/cases/flask_answers.yaml")
    eg.add_argument("--symbols-out", default="evals/cases/flask_symbols.yaml")
    eg.add_argument("--graph-out", default="evals/cases/flask_routes_generated.yaml")
    eg.add_argument("--symbols", type=int, default=14)
    eg.add_argument("--importers", type=int, default=10)
    eg.add_argument("--imports", type=int, default=8)
    eg.set_defaults(func=cmd_eval_generate)

    er2 = ev_sub.add_parser("routes", help="score the planner and graph/coverage routes (no model)")
    er2.add_argument("--cases", nargs="+",
                     default=["evals/cases/flask_routes_generated.yaml",
                              "evals/cases/flask_routes.yaml"])
    er2.add_argument("--repo", required=True)
    er2.add_argument("--tag", default="routes")
    er2.add_argument("--no-save", action="store_true")
    er2.set_defaults(func=cmd_eval_routes)

    ep = ev_sub.add_parser("prepare", help="clone, index and analyse a case file's fixture")
    ep.add_argument("--cases", default="evals/cases/flask_answers.yaml")
    ep.add_argument("--dest", default=".eval-fixtures")
    ep.add_argument("--provider", default="auto")
    ep.set_defaults(func=cmd_eval_prepare)

    eac = ev_sub.add_parser("answers-compare", help="diff two answer runs")
    eac.add_argument("before")
    eac.add_argument("after")
    eac.set_defaults(func=cmd_eval_answers_compare)

    ec = ev_sub.add_parser("compare", help="diff two runs")
    ec.add_argument("before")
    ec.add_argument("after")
    ec.add_argument("--mode", default="hybrid")
    ec.set_defaults(func=cmd_eval_compare)

    s = sub.add_parser("stats", help="what is in the index")
    s.add_argument("path", nargs="?", default=".")
    s.set_defaults(func=cmd_stats)

    sh = sub.add_parser("show", help="symbols and chunks for one file")
    sh.add_argument("file")
    sh.add_argument("path", nargs="?", default=".")
    sh.set_defaults(func=cmd_show)

    g = sub.add_parser("grep", help="lexical search over the index")
    g.add_argument("query")
    g.add_argument("path", nargs="?", default=".")
    g.add_argument("--limit", type=int, default=10)
    g.set_defaults(func=cmd_grep)

    sv = sub.add_parser("serve", help="run the HTTP API")
    sv.add_argument("--host", default="127.0.0.1",
                    help="loopback by default; the server is unauthenticated")
    sv.add_argument("--port", type=int, default=8787)
    sv.add_argument("--root", help="confine every indexable path to this directory")
    sv.add_argument("--log-level", default="info")
    sv.set_defaults(func=cmd_serve)

    return p


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE lines into the environment; real env vars and blanks win."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip("\"'")
        if value:
            os.environ.setdefault(key.strip(), value)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
