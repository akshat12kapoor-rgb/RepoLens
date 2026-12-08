"""The HTTP API.

Every test runs against a real repository built in a tmp directory, with the
registry pointed at tmp state, so nothing here touches the developer's home
directory or any real checkout.

The properties worth guarding are the ones a thin shell gets wrong: path
confinement, that long work streams instead of blocking, that evidence reaches
the client before the prose, and that an unindexed repo says so rather than
returning a confidently empty answer.
"""

from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from repolens.api.app import create_app  # noqa: E402
from repolens.api.registry import PathRefused, Registry  # noqa: E402


@pytest.fixture
def project(repo, store, index):
    """A small indexed, analysed repo on disk."""
    from repolens.core.analyze.pipeline import analyze_repo

    repo.write("pkg/__init__.py", "")
    repo.write("pkg/core.py", '''
        def load_settings(path):
            """Read configuration values from a file on disk."""
            return {"path": path}
    ''')
    repo.write(
        "pkg/api.py",
        "from .core import load_settings\n\n\ndef handler():\n"
        "    return load_settings('x')\n",
    )
    repo.write(
        "tests/test_core.py",
        "from pkg.core import load_settings\n\n\ndef test_it():\n"
        "    assert load_settings('x')\n",
    )
    index()
    repo_id = store.upsert_repo(str(repo.root))
    analyze_repo(store, repo_id, repo.root)
    # Left open on purpose: the conftest `store` fixture owns its lifecycle.
    # The API opens its own connection to the same file, which WAL allows.
    return repo


@pytest.fixture
def client(project, tmp_path_factory):
    app = create_app(state=tmp_path_factory.mktemp("state"))
    with TestClient(app) as c:
        c.repo_path = str(project.root)
        yield c


@pytest.fixture
def registered(client):
    rid = client.post("/repos", json={"path": client.repo_path}).json()["repo_id"]
    return client, rid


def events(response) -> list[tuple[str, dict]]:
    """Parse an SSE body into (event, payload) pairs."""
    out = []
    for block in response.text.split("\n\n"):
        name = payload = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                payload = json.loads(line[6:])
        if name:
            out.append((name, payload))
    return out


# -- registry ----------------------------------------------------------------


def test_registering_a_repo_is_idempotent(client):
    first = client.post("/repos", json={"path": client.repo_path})
    second = client.post("/repos", json={"path": client.repo_path})
    assert first.status_code == 201
    assert first.json()["repo_id"] == second.json()["repo_id"]
    assert first.json()["indexed"] is True


def test_a_missing_path_is_refused(client):
    assert client.post("/repos", json={"path": "/no/such/place"}).status_code == 400


def test_root_confinement_refuses_paths_outside_it(tmp_path, tmp_path_factory):
    """A server given a root must not be talked into indexing outside it."""
    inside = tmp_path / "inside"
    inside.mkdir()
    outside = tmp_path_factory.mktemp("outside")
    app = create_app(root=tmp_path, state=tmp_path_factory.mktemp("state2"))
    with TestClient(app) as c:
        assert c.post("/repos", json={"path": str(inside)}).status_code == 201
        refused = c.post("/repos", json={"path": str(outside)})
        assert refused.status_code == 400
        assert "outside the server root" in refused.json()["detail"]


def test_confinement_is_rechecked_on_every_lookup(tmp_path, tmp_path_factory):
    """A registry entry written before a root was set must not outlive it."""
    state = tmp_path_factory.mktemp("state3")
    target = tmp_path_factory.mktemp("elsewhere")
    repo = Registry(root=None, state=state).register(target)

    confined = Registry(root=tmp_path, state=state)
    with pytest.raises(PathRefused):
        confined.get(repo.id)


def test_unknown_repo_is_404(client):
    assert client.get("/repos/deadbeefcafe/overview").status_code == 404


def test_forgetting_a_repo_leaves_its_index_on_disk(registered):
    client, rid = registered
    index_db = client.repo_path + "/.repolens/index.db"
    assert os.path.exists(index_db)
    assert client.delete(f"/repos/{rid}").status_code == 200
    assert client.get(f"/repos/{rid}/overview").status_code == 404
    assert os.path.exists(index_db), "unregistering must not delete the index"


# -- overview, modules, graph ------------------------------------------------


def test_health_reports_root_and_repo_count(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["root"] is None


def test_overview_reports_persisted_analysis(registered):
    client, rid = registered
    body = client.get(f"/repos/{rid}/overview").json()
    assert body["analyzed"] is True
    assert body["counts"]["files"] > 0
    assert body["card"].startswith("# Repository:")
    assert any(m["name"] for m in body["modules"])
    assert "import_cycles" in body["findings"]


def test_module_detail_lists_members_and_neighbours(registered):
    client, rid = registered
    mid = client.get(f"/repos/{rid}/modules").json()["modules"][0]["id"]
    body = client.get(f"/repos/{rid}/modules/{mid}").json()
    assert body["module"]["id"] == mid
    assert body["members"], "a module must list its files"
    assert all("path" in m for m in body["members"])
    assert isinstance(body["depends_on"], list)


def test_unknown_module_is_404(registered):
    client, rid = registered
    assert client.get(f"/repos/{rid}/modules/99999").status_code == 404


def test_module_graph_has_nodes_and_weighted_edges(registered):
    client, rid = registered
    body = client.get(f"/repos/{rid}/graph", params={"scope": "module"}).json()
    assert body["scope"] == "module"
    assert body["nodes"]
    assert all({"source", "target", "weight"} <= set(e) for e in body["edges"])


def test_file_graph_focus_returns_a_neighbourhood(registered):
    client, rid = registered
    body = client.get(
        f"/repos/{rid}/graph", params={"scope": "file", "focus": "pkg/core.py"}
    ).json()
    ids = {n["id"] for n in body["nodes"]}
    assert "pkg/core.py" in ids
    assert "pkg/api.py" in ids, "the importer is one hop away"


def test_file_graph_focus_on_an_unindexed_path_is_404(registered):
    client, rid = registered
    resp = client.get(
        f"/repos/{rid}/graph", params={"scope": "file", "focus": "nope.py"}
    )
    assert resp.status_code == 404


def test_graph_edges_only_reference_returned_nodes(registered):
    client, rid = registered
    body = client.get(f"/repos/{rid}/graph", params={"scope": "file"}).json()
    ids = {n["id"] for n in body["nodes"]}
    for edge in body["edges"]:
        assert edge["source"] in ids and edge["target"] in ids


def test_clusters_endpoint_reports_whether_leiden_is_present(registered):
    client, rid = registered
    body = client.get(f"/repos/{rid}/clusters").json()
    assert "leiden_available" in body and isinstance(body["clusters"], list)


# -- coverage ----------------------------------------------------------------


def test_coverage_ranks_by_risk(registered):
    client, rid = registered
    body = client.get(f"/repos/{rid}/coverage").json()
    assert body["ranked_by"] == "risk"
    risks = [f["risk"] for f in body["files"]]
    assert risks == sorted(risks, reverse=True)
    assert body["rollup"]["available"] is True


def test_coverage_can_be_sorted_by_path(registered):
    client, rid = registered
    body = client.get(f"/repos/{rid}/coverage", params={"sort": "path"}).json()
    paths = [f["path"] for f in body["files"]]
    assert paths == sorted(paths)


def test_coverage_rejects_an_unknown_sort(registered):
    client, rid = registered
    resp = client.get(f"/repos/{rid}/coverage", params={"sort": "vibes"})
    assert resp.status_code == 422


# -- search ------------------------------------------------------------------


def test_search_returns_citable_hits(registered):
    client, rid = registered
    body = client.get(
        f"/repos/{rid}/search", params={"q": "load_settings", "mode": "lexical"}
    ).json()
    assert body["hits"]
    top = body["hits"][0]
    assert top["citation"] == f"{top['path']}:{top['start_line']}-{top['end_line']}"
    assert "vector" not in body["channels"]


def test_search_text_is_opt_in(registered):
    client, rid = registered
    without = client.get(
        f"/repos/{rid}/search", params={"q": "load_settings", "mode": "lexical"}
    ).json()["hits"][0]
    assert "text" not in without

    with_text = client.get(
        f"/repos/{rid}/search",
        params={"q": "load_settings", "mode": "lexical", "text": True},
    ).json()["hits"][0]
    assert with_text["text"]


def test_search_rejects_an_unknown_mode_and_an_empty_query(registered):
    client, rid = registered
    bad_mode = client.get(f"/repos/{rid}/search", params={"q": "x", "mode": "magic"})
    assert bad_mode.status_code == 422
    assert client.get(f"/repos/{rid}/search", params={"q": ""}).status_code == 422


def test_search_on_an_unindexed_repo_says_so(client, tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    rid = client.post("/repos", json={"path": str(bare)}).json()["repo_id"]
    resp = client.get(f"/repos/{rid}/search", params={"q": "anything"})
    assert resp.status_code == 409
    assert "not indexed" in resp.json()["detail"]


# -- indexing jobs -----------------------------------------------------------


def test_index_returns_a_job_and_streams_to_completion(registered):
    client, rid = registered
    accepted = client.post(
        f"/repos/{rid}/index", json={"analyze": False, "embed": False}
    )
    assert accepted.status_code == 202
    body = accepted.json()
    assert body["stream"] == f"/repos/{rid}/jobs/{body['job_id']}"

    with client.stream("GET", body["stream"]) as stream:
        assert stream.status_code == 200
        stream.read()
        names = [n for n, _ in events(stream)]
    assert names[-1] == "done", names


def test_a_job_stream_replays_events_for_a_late_subscriber(registered):
    """A fast job must not be invisible to a client that connects after it."""
    client, rid = registered
    job_id = client.post(
        f"/repos/{rid}/index", json={"analyze": False, "embed": False}
    ).json()["job_id"]

    with client.stream("GET", f"/repos/{rid}/jobs/{job_id}") as first:
        first.read()  # drain once, so the job is certainly finished
    with client.stream("GET", f"/repos/{rid}/jobs/{job_id}") as second:
        second.read()
        replayed = [n for n, _ in events(second)]
    assert "done" in replayed


def test_job_result_carries_the_index_summary(registered):
    client, rid = registered
    job_id = client.post(
        f"/repos/{rid}/index", json={"analyze": False, "embed": False}
    ).json()["job_id"]
    with client.stream("GET", f"/repos/{rid}/jobs/{job_id}") as stream:
        stream.read()
        payloads = dict(events(stream))
    assert "files scanned" in payloads["done"]["index"]

    listed = client.get(f"/repos/{rid}/jobs").json()["jobs"]
    assert listed[0]["status"] == "done"


def test_unknown_job_is_404(registered):
    client, rid = registered
    assert client.get(f"/repos/{rid}/jobs/nope").status_code == 404


# -- ask ---------------------------------------------------------------------


def test_ask_streams_evidence_before_the_answer(registered):
    """The design's claim: the caller sees which files are being read while the
    answer is still being produced."""
    client, rid = registered
    with client.stream(
        "POST", f"/repos/{rid}/ask",
        json={"question": "How are settings loaded?", "model": "echo"},
    ) as stream:
        assert stream.status_code == 200
        stream.read()
        names = [n for n, _ in events(stream)]
    assert names[0] == "accepted"
    assert "evidence" in names and "answer" in names
    assert names.index("evidence") < names.index("answer")
    assert names[-1] == "done"


def test_ask_reports_citation_precision_and_cited_evidence(registered):
    client, rid = registered
    with client.stream(
        "POST", f"/repos/{rid}/ask",
        json={"question": "How are settings loaded?", "model": "echo"},
    ) as stream:
        stream.read()
        payloads = dict(events(stream))
    assert payloads["done"]["citation_precision"] == 1.0
    assert payloads["done"]["unsupported"] == 0
    assert payloads["evidence"]["used"] <= payloads["evidence"]["budget"]
    for citation in payloads["answer"]["citations"]:
        assert citation["status"] in ("ok", "repaired")


def test_ask_respects_an_explicit_budget(registered):
    client, rid = registered
    with client.stream(
        "POST", f"/repos/{rid}/ask",
        json={"question": "How are settings loaded?", "model": "echo",
              "budget": 1500},
    ) as stream:
        stream.read()
        payloads = dict(events(stream))
    assert payloads["evidence"]["budget"] == 1500
    assert payloads["evidence"]["used"] <= 1500


def test_ask_rejects_an_empty_question(registered):
    client, rid = registered
    assert client.post(f"/repos/{rid}/ask", json={"question": "   "}).status_code == 400


def test_ask_on_an_unindexed_repo_says_so(client, tmp_path):
    bare = tmp_path / "bare2"
    bare.mkdir()
    rid = client.post("/repos", json={"path": str(bare)}).json()["repo_id"]
    assert client.post(f"/repos/{rid}/ask", json={"question": "where?"}).status_code == 409
