"""Module inference.

The design intended Leiden communities to *be* the modules, with the directory
tree only reconciling their names. Measured on Django, that does not hold: its
communities are 0% directory-cohesive at coarse resolution and never exceed 38%
at fine resolution. Django's dependency communities genuinely cut across its
tree, so presenting them as modules produces a map no Django developer would
recognise.

So identity comes from the directory tree -- which is what the authors chose and
what readers navigate by -- and the graph does the work it is actually good at:

  1. directories  -- module identity and membership, thin ones folded upward
  2. centrality   -- which files inside a module matter, and which modules do
  3. coupling     -- fan-in/out and instability computed on real import edges
  4. communities  -- Leiden clusters reported as *findings* when they span
                     several modules, because a dependency cluster the tree
                     cannot show is exactly what a newcomer needs told

Clustering is optional; without `leidenalg` everything but step 4 still works.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from repolens.core.analyze.graph import Graph, GraphMetrics
from repolens.langs.registry import is_code

DOMINANCE = 0.8  # share of a cluster inside one directory to adopt its identity
SEED = 20240101  # clustering must be reproducible run to run
RESOLUTIONS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


@dataclass
class Module:
    name: str
    path_prefix: str
    role: str
    members: list[int] = field(default_factory=list)
    centrality: dict[int, float] = field(default_factory=dict)
    cross_cutting: bool = False
    fan_in: int = 0
    fan_out: int = 0
    instability: float = 0.0
    summary: str = ""
    members_sha: str = ""   # cache key: every input of the summary (see members_sha())

    def top_members(self, n: int = 8) -> list[int]:
        return sorted(self.members, key=lambda f: -self.centrality.get(f, 0.0))[:n]




@dataclass
class CrossCutting:
    """A dependency cluster that does not respect the directory tree."""

    files: list[int]
    modules: list[str]
    size: int


@dataclass
class Inference:
    modules: list[Module]
    cross_cutting: list[CrossCutting] = field(default_factory=list)


def leiden_available() -> bool:
    try:
        import igraph  # noqa: F401
        import leidenalg  # noqa: F401
    except Exception:
        return False
    return True


# -- module identity: the directory tree -------------------------------------

MIN_GROUP = 3


def _dirname(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def _group_by_directory(files: list[int], path_of, target: int) -> dict[str, list[int]]:
    """Directory groups, folding thin ones upward until the map is readable.

    A repo has far more directories than modules. Folding a directory of one or
    two files into its parent is what turns 208 nominal groups into the couple
    of dozen a person would actually draw.
    """
    min_group = MIN_GROUP
    while True:
        groups: dict[str, list[int]] = defaultdict(list)
        for fid in files:
            groups[_dirname(path_of[fid])].append(fid)
        changed = True
        while changed:
            changed = False
            for directory in sorted(groups, key=lambda d: -d.count("/")):
                if directory and len(groups[directory]) < min_group:
                    parent = _dirname(directory)
                    groups[parent].extend(groups.pop(directory))
                    changed = True
                    break
        groups = {d: f for d, f in groups.items() if f}
        if len(groups) <= target or min_group > 512:
            return groups
        min_group *= 2


PACKAGING_DIRS = ("src", "lib", "packages", "source", "app")


def module_name(directory: str) -> str:
    """A readable name from a directory path.

    Packaging wrappers are dropped so `src/flask/json` reads as `flask.json` --
    but only when something survives: a module whose directory *is* `lib` keeps
    that name rather than collapsing to "root".
    """
    parts = [seg for seg in directory.split("/") if seg]
    if not parts:
        return "root"
    trimmed = [seg for seg in parts if seg not in PACKAGING_DIRS]
    return ".".join((trimmed or parts[-1:])[-2:])


def _classify(instability: float, is_test: bool) -> str:
    if is_test:
        return "test"
    if instability >= 0.75:
        return "entrypoint"  # depends on much, depended on by little
    if instability <= 0.25:
        return "util"  # depended on by much, depends on little
    return "core"


# -- communities: reported as findings, not as modules ------------------------


def _communities(g: Graph, keep: list[int]) -> list[list[int]]:
    import igraph
    import leidenalg

    local = {node: i for i, node in enumerate(keep)}
    edges, weights = [], []
    for (a, b), w in g.weight.items():
        if a in local and b in local and a != b:
            edges.append((local[a], local[b]))
            weights.append(w)
    if not edges:
        return []

    ig = igraph.Graph(n=len(keep), edges=edges, directed=False)
    ig.es["weight"] = weights
    # Direction is dropped on purpose: for "what belongs together", A importing
    # B and B importing A are the same evidence of cohesion.
    target = max(2, int(math.sqrt(len(keep))))
    best, best_gap = None, None
    for resolution in RESOLUTIONS:
        part = leidenalg.find_partition(
            ig, leidenalg.RBConfigurationVertexPartition,
            weights="weight", resolution_parameter=resolution, seed=SEED,
        )
        gap = abs(len([c for c in part if len(c) > 1]) - target)
        if best_gap is None or gap < best_gap:
            best, best_gap = part, gap
    return [[keep[i] for i in comm] for comm in best if len(comm) > 1]


def find_cross_cutting(
    g: Graph, members: list[int], owner: dict[int, str], path_of,
    *, min_size: int = 5, min_modules: int = 3,
) -> list[CrossCutting]:
    """Dependency clusters that span several modules.

    These are the structures the directory tree cannot show, and the reason to
    run community detection at all.
    """
    if not leiden_available():
        return []
    idx = [g.index[f] for f in members if f in g.index]
    out: list[CrossCutting] = []
    for comm in _communities(g, idx):
        # _communities works in graph-index space; map back to file ids.
        comm = [g.nodes[i] for i in comm]
        spanned = Counter(owner[f] for f in comm if f in owner)
        if len(comm) >= min_size and len(spanned) >= min_modules:
            out.append(
                CrossCutting(
                    files=sorted(comm),
                    modules=[name for name, _ in spanned.most_common()],
                    size=len(comm),
                )
            )
    out.sort(key=lambda c: (-c.size, c.modules[0] if c.modules else ""))
    return out


# -- driver -------------------------------------------------------------------


def infer(store, repo_id: int, g: Graph, metrics: GraphMetrics) -> Inference:
    rows = {int(r["id"]): r for r in store.all_files(repo_id)}
    path_of = {fid: r["path"] for fid, r in rows.items()}
    is_test = {fid: bool(r["is_test"]) for fid, r in rows.items()}
    code = {fid: is_code(r["lang"]) for fid, r in rows.items()}

    # Modules describe code. A directory of .rst files is not an architectural
    # module, and letting docs form modules buries the ones that matter.
    source = [f for f in g.nodes if code.get(f) and not is_test.get(f)]
    target = max(6, min(40, int(2 * math.sqrt(max(len(source), 1)))))
    groups = _group_by_directory(source, path_of, target)

    modules = [
        Module(
            name=module_name(directory),
            path_prefix=directory,
            role="core",
            members=sorted(files),
            centrality={f: metrics.pagerank.get(f, 0.0) for f in files},
        )
        for directory, files in sorted(groups.items())
    ]

    owner = {f: m.name for m in modules for f in m.members}
    _attach_tests(modules, g, metrics, path_of, is_test, code)
    _score(modules, g, is_test)
    modules.sort(key=lambda m: -sum(m.centrality.values()))

    return Inference(
        modules=modules,
        cross_cutting=find_cross_cutting(g, source, owner, path_of),
    )


def _attach_tests(modules, g, metrics, path_of, is_test, code) -> None:
    """A test belongs with what it exercises, not in a separate 'tests' pile."""
    owner: dict[int, int] = {}
    for mi, module in enumerate(modules):
        for fid in module.members:
            owner[fid] = mi

    leftovers: list[int] = []
    for fid in g.nodes:
        if not is_test.get(fid) or not code.get(fid):
            continue
        votes: Counter[int] = Counter()
        for j in g.out[g.index[fid]]:
            mi = owner.get(g.nodes[j])
            if mi is not None:
                votes[mi] += 1
        if votes:
            mi = votes.most_common(1)[0][0]
            modules[mi].members.append(fid)
            modules[mi].centrality[fid] = metrics.pagerank.get(fid, 0.0)
        else:
            leftovers.append(fid)

    if leftovers:
        for directory, files in _group_by_directory(leftovers, path_of, 8).items():
            modules.append(
                Module(name=f"tests: {module_name(directory)}", path_prefix=directory,
                       role="test", members=sorted(files),
                       centrality={f: metrics.pagerank.get(f, 0.0) for f in files})
            )


def _score(modules: list[Module], g: Graph, is_test) -> None:
    owner: dict[int, int] = {}
    for mi, module in enumerate(modules):
        for fid in module.members:
            owner[fid] = mi

    for mi, module in enumerate(modules):
        incoming = outgoing = 0
        for fid in module.members:
            i = g.index.get(fid)
            if i is None:
                continue
            outgoing += sum(1 for j in g.out[i] if owner.get(g.nodes[j], mi) != mi)
            incoming += sum(1 for j in g.inn[i] if owner.get(g.nodes[j], mi) != mi)
        module.fan_in, module.fan_out = incoming, outgoing
        total = incoming + outgoing
        # Martin's instability: 0 = maximally depended upon, 1 = depends on all.
        module.instability = (outgoing / total) if total else 0.0
        module.role = _classify(
            module.instability, all(is_test.get(f) for f in module.members)
        )


SUMMARY_TOP_MEMBERS = 12  # covers every "top N" the summarizers look at


def members_sha(store, module: Module, variant: str = "") -> str:
    """The summary cache key: everything a module's summary is derived from.

    Membership and file contents are not enough. The summary names the module's
    most central files and quotes its fan-in/fan-out, so the *ranking* and the
    graph numbers are inputs too -- when the import graph changes (a parser fix
    that finds lazy imports) while no file does, a content-only key reuses a
    summary that describes the old graph. `variant` separates summarizers, so a
    heuristic summary is never served in place of a model's.

    Same rule as the embedding cache: the key must cover every input of the
    value it guards, or an edit silently reuses stale output.
    """
    if not module.members:
        return hashlib.sha256(variant.encode()).hexdigest()
    rows = store.conn.execute(
        "SELECT id, path, sha256 FROM files WHERE id IN (%s) ORDER BY path"
        % ",".join("?" * len(module.members)),
        module.members,
    ).fetchall()
    path_of = {r["id"]: r["path"] for r in rows}
    top = [path_of.get(f, "") for f in module.top_members(SUMMARY_TOP_MEMBERS)]
    parts = [
        variant, module.name, module.path_prefix, module.role,
        f"{module.fan_in}/{module.fan_out}/{module.instability:.4f}",
        "|".join(top),
        "".join(r["sha256"] for r in rows),
    ]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def cached_summaries(store, repo_id: int) -> dict[str, str]:
    return {
        r["members_sha"]: r["summary"]
        for r in store.conn.execute(
            "SELECT members_sha, summary FROM modules "
            "WHERE repo_id = ? AND summary IS NOT NULL AND summary != ''",
            (repo_id,),
        )
    }


def persist(store, repo_id: int, modules: list[Module]) -> None:
    with store.transaction():
        store.conn.execute("DELETE FROM modules WHERE repo_id = ?", (repo_id,))
        for module in modules:
            cur = store.conn.execute(
                "INSERT INTO modules(repo_id, name, path_prefix, role, summary, "
                "members_sha, fan_in, fan_out, instability) VALUES (?,?,?,?,?,?,?,?,?)",
                (repo_id, module.name, module.path_prefix, module.role,
                 module.summary, module.members_sha, module.fan_in,
                 module.fan_out, module.instability),
            )
            mid = int(cur.lastrowid)
            store.conn.executemany(
                "INSERT INTO module_members(module_id, file_id, centrality) VALUES (?,?,?)",
                [(mid, f, module.centrality.get(f, 0.0)) for f in module.members],
            )
