"""The file dependency graph and its derived metrics.

Everything here is deterministic and recomputed wholesale: the graph is cheap
to rebuild (a 3,400-file repo takes well under a second) and an incrementally
maintained centrality score is a consistency bug waiting to happen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from repolens.core.analyze.imports import DERIVED

DAMPING = 0.85
MAX_ITERS = 100
TOLERANCE = 1e-8


@dataclass
class Graph:
    nodes: list[int]  # file ids, index order
    index: dict[int, int] = field(default_factory=dict)
    out: list[list[int]] = field(default_factory=list)
    inn: list[list[int]] = field(default_factory=list)
    weight: dict[tuple[int, int], int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.nodes)

    def edge_count(self) -> int:
        return sum(len(o) for o in self.out)


def build(store, repo_id: int, *, include_tests: bool = True) -> Graph:
    """An import edge src -> dst means "src depends on dst"."""
    rows = store.all_files(repo_id)
    if not include_tests:
        rows = [r for r in rows if not r["is_test"]]
    nodes = [int(r["id"]) for r in rows]
    g = Graph(nodes=nodes, index={fid: i for i, fid in enumerate(nodes)})
    g.out = [[] for _ in nodes]
    g.inn = [[] for _ in nodes]

    seen: set[tuple[int, int]] = set()
    for row in store.conn.execute(
        "SELECT src_file, dst_file FROM edges "
        "WHERE repo_id = ? AND kind = ? AND dst_file IS NOT NULL",
        (repo_id, DERIVED),
    ):
        a, b = g.index.get(int(row[0])), g.index.get(int(row[1]))
        if a is None or b is None or a == b:  # self-imports carry no information
            continue
        g.weight[(a, b)] = g.weight.get((a, b), 0) + 1
        if (a, b) in seen:
            continue
        seen.add((a, b))
        g.out[a].append(b)
        g.inn[b].append(a)
    return g


def pagerank(g: Graph, damping: float = DAMPING) -> list[float]:
    """Rank flows along out-edges, so a widely-imported file accumulates it.

    Note this runs on the graph as stored, not reversed: an edge already points
    from the importer to the thing it depends on, which is the direction of
    endorsement PageRank expects.
    """
    n = len(g)
    if n == 0:
        return []
    rank = [1.0 / n] * n
    dangling = [i for i in range(n) if not g.out[i]]
    for _ in range(MAX_ITERS):
        leaked = damping * sum(rank[i] for i in dangling) / n
        nxt = [(1.0 - damping) / n + leaked] * n
        for i in range(n):
            outs = g.out[i]
            if not outs:
                continue
            share = damping * rank[i] / len(outs)
            for j in outs:
                nxt[j] += share
        delta = sum(abs(nxt[i] - rank[i]) for i in range(n))
        rank = nxt
        if delta < TOLERANCE:
            break
    return rank


def sccs(g: Graph) -> list[list[int]]:
    """Tarjan's algorithm, iterative.

    Recursion would blow the stack on a real repo: import chains hundreds deep
    are ordinary in a large codebase.
    """
    n = len(g)
    index_of = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    stack: list[int] = []
    result: list[list[int]] = []
    counter = 0

    for root in range(n):
        if index_of[root] != -1:
            continue
        work: list[tuple[int, int]] = [(root, 0)]
        while work:
            v, pi = work[-1]
            if pi == 0:
                index_of[v] = low[v] = counter
                counter += 1
                stack.append(v)
                on_stack[v] = True
            recursed = False
            for i in range(pi, len(g.out[v])):
                w = g.out[v][i]
                if index_of[w] == -1:
                    work[-1] = (v, i + 1)
                    work.append((w, 0))
                    recursed = True
                    break
                if on_stack[w]:
                    low[v] = min(low[v], index_of[w])
            if recursed:
                continue
            if low[v] == index_of[v]:
                component = []
                while True:
                    w = stack.pop()
                    on_stack[w] = False
                    component.append(w)
                    if w == v:
                        break
                if len(component) > 1:
                    result.append(sorted(component))
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
    result.sort(key=lambda c: (-len(c), c[0]))
    return result


@dataclass
class GraphMetrics:
    pagerank: dict[int, float]
    fan_in: dict[int, int]
    fan_out: dict[int, int]
    scc_of: dict[int, int]
    cycles: list[list[int]]  # file ids, largest first

    def summary(self) -> str:
        biggest = len(self.cycles[0]) if self.cycles else 0
        return (
            f"{len(self.pagerank)} files · {len(self.cycles)} import cycles"
            + (f" (largest {biggest} files)" if biggest else "")
        )


def compute(g: Graph) -> GraphMetrics:
    ranks = pagerank(g)
    components = sccs(g)
    scc_of: dict[int, int] = {}
    for cid, comp in enumerate(components):
        for i in comp:
            scc_of[g.nodes[i]] = cid
    return GraphMetrics(
        pagerank={g.nodes[i]: ranks[i] for i in range(len(g))},
        fan_in={g.nodes[i]: len(g.inn[i]) for i in range(len(g))},
        fan_out={g.nodes[i]: len(g.out[i]) for i in range(len(g))},
        scc_of=scc_of,
        cycles=[[g.nodes[i] for i in comp] for comp in components],
    )


def persist(store, metrics: GraphMetrics) -> None:
    with store.transaction():
        store.conn.executemany(
            "INSERT INTO file_metrics(file_id, pagerank, fan_in, fan_out, scc_id) "
            "VALUES (?,?,?,?,?) ON CONFLICT(file_id) DO UPDATE SET "
            "pagerank=excluded.pagerank, fan_in=excluded.fan_in, "
            "fan_out=excluded.fan_out, scc_id=excluded.scc_id",
            [
                (fid, metrics.pagerank[fid], metrics.fan_in[fid],
                 metrics.fan_out[fid], metrics.scc_of.get(fid))
                for fid in metrics.pagerank
            ],
        )
