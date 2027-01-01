"""Local-only G3 integration test. Never accept an existing database URI."""

import csv
import io
import json
import logging
import os
import secrets
import subprocess
import time
from contextlib import contextmanager
from xml.etree import ElementTree

from backend.infrastructure.eval.controlled_resources import verify_database
from backend.infrastructure.graph.kg_store import Neo4jGraphStore
from backend.infrastructure.retrieval.release import require_release
from scripts.prepare_stage4_graph import (
    BASE,
    DEST,
    ROOT,
    check,
    load_graph,
    prepare,
    read,
    save,
    sha,
)


def docker(*args, **kwargs):
    return subprocess.check_output(["docker", *args], text=True, **kwargs).strip()


@contextmanager
def temporary_database():
    password = secrets.token_hex(24)
    cid = docker(
        "run",
        "--rm",
        "-d",
        "--pull=never",
        "--memory=2g",
        "-p",
        "127.0.0.1::7687",
        "-e",
        "NEO4J_AUTH",
        "-e",
        "NEO4J_server_memory_heap_initial__size=256m",
        "-e",
        "NEO4J_server_memory_heap_max__size=768m",
        "-e",
        "NEO4J_server_memory_pagecache_size=384m",
        "neo4j:5-community",
        env={**os.environ, "NEO4J_AUTH": "neo4j/" + password},
    )
    try:
        endpoint = docker("port", cid, "7687/tcp")
        check(endpoint.startswith("127.0.0.1:") and endpoint.split(":")[1].isdigit(), "port")
        store = Neo4jGraphStore("bolt://" + endpoint, "neo4j", password)
        try:
            for _ in range(60):
                try:
                    count = store.read("MATCH (n) RETURN count(n) AS n")
                    break
                except Exception:
                    time.sleep(2)
            else:
                raise TimeoutError("temporary database did not start")
            check(count == [{"n": 0}], "expected empty database")
            yield store
        finally:
            store.close()
    finally:
        docker("stop", cid)
        check(not docker("ps", "-aq", "--filter", "id=" + cid), "temporary database still present")


def import_candidate(store):
    print("Importing candidate", flush=True)
    print(store.load(load_graph(DEST)), flush=True)

    result = verify_database(store, DEST / "nodes.jsonl", DEST / "edges.jsonl")
    print(result, flush=True)
    return result


def check_documents(store, cat):
    from backend.infrastructure.graph.v2_retrieval import _measurement_documents, graph_v2_retrieve
    from backend.infrastructure.tools.query_templates import (
        MEASUREMENT_RETURN_EVIDENCE,
        pdf_projection,
    )
    from backend.workflows.research.nodes.graph_query import row_to_document

    g = cat.snapshot
    targets = {
        i: json.loads(n["recovery_json"])["fields"]
        for i, n in g.nodes.items()
        if n.get("recovery_json")
    }
    check(sum(map(len, targets.values())) == 812, "recovery count")

    def verify(doc, key):
        meta = doc.metadata
        record = json.loads(g.nodes[key]["source_record_json"])
        check(
            meta.get("condition_recovery") == targets[key]
            and meta.get("page") == record["evidence_page"]
            and meta["evidence_quote"] == record["evidence_quote"],
            (key, meta.get("page"), record["evidence_page"]),
        )

    found = set()
    for mid, n in g.nodes.items():
        if n["_label"] != "Material":
            continue
        for doc in _measurement_documents(g, mid, DEST, None, targets.keys()):
            key = doc.metadata["measurement_id"]
            verify(doc, key)
            found.add(key)
    check(found == targets.keys(), "snapshot document coverage")
    query = (
        "MATCH (m:Material)-[:HAS_MEASUREMENT]->(x:Measurement) WHERE x.recovery_json IS NOT NULL "
        + pdf_projection(MEASUREMENT_RETURN_EVIDENCE)
    )
    remote = set()
    for i, row in enumerate(store.read(query)):
        key = "Measurement:" + row["measurement_id"]
        verify(row_to_document(row, i, "template"), key)
        remote.add(key)
    check(remote == found, "Neo4j document coverage")
    cases = read(BASE / "probe.json")["queries"]
    for case in cases:
        docs = graph_v2_retrieve(
            case["query"], graph_dir=DEST, aliases_path=ROOT / "data/kg/aliases.csv", top_k=100
        )[0]
        check(sorted(d.metadata["measurement_id"] for d in docs) == case["ids"], case["query"])
    return dict(
        measurements=len(found), fields=812, paths=["GraphRAG", "Neo4j"], sample_queries=len(cases)
    )


def check_queries(container, store):
    from backend.infrastructure.tools.graph_tool import GraphQueryTool
    from backend.infrastructure.tools.query_templates import (
        MEASUREMENT_RETURN_EVIDENCE,
        pdf_projection,
    )
    from backend.infrastructure.tools.text2cypher import PDF_SYSTEM_PROMPT, Text2Cypher
    from backend.workflows.research.nodes.graph_query import row_to_document

    tool = container.graph_query_tool
    title = container.catalog.snapshot.nodes["Publication:P0109"]["title"]
    tested = {}
    for sample, expected in [
        ("NFM-950", [118.5]),
        ("NFM-1000", [98, 118, 127.3]),
        ("NFM-1050", [120.9]),
    ]:
        result = tool.query(
            f"In “{title}”, what specific capacity is reported for sample {sample} at 0.1C, after 1 cycles?"
        )
        values = sorted(r["value"] for r in result.rows)
        check(
            values == expected
            and all(
                r["material_mention"] == sample
                and r["paper_id"] == "P0109"
                and "recovery_json" in r
                for r in result.rows
            ),
            (sample, values, result.method),
        )
        tested[sample] = values

    class Replay:
        draft = (
            "MATCH (m:Material)-[:HAS_MEASUREMENT]->(x:Measurement {property:'specific_capacity'}) "
            "WHERE x.paper_id='P1307' AND x.value=160.1 AND x.material_mention='Na-LNM' "
            + pdf_projection(MEASUREMENT_RETURN_EVIDENCE)
            + " LIMIT 10"
        )

        async def complete(self, messages):
            check(messages[0]["content"] == PDF_SYSTEM_PROMPT, "prompt")
            return json.dumps({"cypher": self.draft}), {}

    replay = Replay()
    simulated = GraphQueryTool(Text2Cypher(replay, store, pdf=True), store, pdf=True)
    result = simulated.query("P1307 Na-LNM 比容量")
    check(result.method == "text2cypher" and len(result.rows) == 1, result.method)
    meta = row_to_document(result.rows[0], 0, result.method).metadata
    check(
        meta["page"] == 3 and meta["condition_recovery"]["temperature_C"]["pages"] == [2],
        "separate evidence pages",
    )
    replay.draft = None
    fallback = simulated.query("Which materials have the highest capacity?")
    check(fallback.method == "template:top_materials" and fallback.rows, fallback.method)
    return dict(
        P0109_01C_cycle1=tested,
        text2cypher="offline draft, real EXPLAIN and read",
        fallback=fallback.method,
    )


def check_api(app, cat, facts):
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        return check_http(client, cat, facts)


def check_http(client, cat, facts):
    from backend.infrastructure.graph.catalog import Catalog

    def get(path, params=None):
        response = client.get(path, params=params)
        response.raise_for_status()
        return response

    def screen(samples, **kwargs):
        response = client.post(
            "/tasks/materials",
            json=dict(property="specific_capacity", materials=samples, limit=50, **kwargs),
        )
        response.raise_for_status()
        return response.json()["groups"]

    names = ["NFM-950", "NFM-1000"]
    for name in names:
        payload = get("/graph/data", {"q": name}).json()
        local = Catalog(DEST).get_graph_data(q=name)
        check(
            payload["origin"] == "Neo4j"
            and payload["version"] == DEST.name
            and {n["id"] for n in payload["nodes"]} == {n.id for n in local.nodes},
            name,
        )
        check(
            all(
                n["details"]["material_mention"] == name
                for n in payload["nodes"]
                if n["type"] == "property"
            ),
            "mixed graph",
        )
    groups = screen(names)
    counts = [sum(r["paper"] == "P0109" for r in group["rows"]) for group in groups]
    check(
        counts == [3, 5]
        and all(r["material"] == group["term"] for group in groups for r in group["rows"]),
        counts,
    )
    rows = screen(["Na-LNM"], temperature_C=25)[0]["rows"]
    check(
        any(
            r["paper"] == "P1307"
            and r["value"] == 160.1
            and r["condition_recovery"]["temperature_C"]["pages"] == [2]
            for r in rows
        ),
        "filter recovered value",
    )
    print("Checking exports", flush=True)
    nodes = {k: n for k, n in cat.snapshot.nodes.items() if n["_label"] == "Measurement"}
    for fmt in ["jsonl", "csv"]:
        res = get("/export/" + fmt)
        records = (
            map(json.loads, res.content.splitlines())
            if fmt == "jsonl"
            else csv.DictReader(io.StringIO(res.text))
        )
        ids = set()
        for row in records:
            key = row["id"]
            check(
                key not in ids
                and row["source_record_sha256"] == nodes[key]["source_record_sha256"],
                key,
            )
            check((row.get("recovery_json") or None) == nodes[key].get("recovery_json"), key)
            if nodes[key].get("recovery_json"):
                for f, item in json.loads(nodes[key]["recovery_json"])["fields"].items():
                    check(str(row[f]) == str(item["value"]), key)
            ids.add(key)
        check(ids == nodes.keys(), fmt)
        del res
    counts_xml = {"node": 0, "edge": 0}
    for _, el in ElementTree.iterparse(io.BytesIO(get("/graph/export").content)):
        name = el.tag.split("}")[-1]
        if name in counts_xml:
            counts_xml[name] += 1
        el.clear()
    check(counts_xml == dict(node=facts["nodes"], edge=facts["edges"]), counts_xml)
    return dict(
        graph_origin="Neo4j",
        snapshot_matches=True,
        P0109_counts=counts,
        temperature_filter=True,
        graphml=counts_xml,
        csv=len(nodes),
        jsonl=len(nodes),
    )


def run_checks(store, facts):
    from backend.api.app import create_app
    from backend.config.settings import AppSettings
    from backend.config.v2_features import V2FeatureSettings
    from backend.infrastructure.graph.catalog import Catalog

    profile = read(ROOT / "config/retrieval-full.json")
    index = ROOT / profile["index"]
    binding = require_release(index)
    check(
        binding["index_manifest_sha256"] == profile["index_manifest_sha256"]
        and (not profile["graph_enabled"] or profile["graph_manifest_sha256"] == sha(DEST / "manifest.json")),
        "profile changed",
    )
    try:
        require_release(index, DEST)
    except ValueError as err:
        check("complete extraction" in str(err), str(err))
    else:
        raise ValueError("expected incomplete release to stay blocked")
    app = create_app(AppSettings(_env_file=None))
    container = app.state.container
    container.release_binding = binding
    container.v2_features = V2FeatureSettings(
        _env_file=None, GRAPH_QUERY_ENABLED=True, GRAPH_QUERY_TEXT2CYPHER=False
    )
    container.graph_reader = store
    container.catalog = Catalog(DEST, store)
    report = dict(
        database=facts,
        manifest_sha256=sha(DEST / "manifest.json"),
        scope="isolated FastAPI TestClient with injected catalog and graph reader",
        release_blocked=True,
        external_inference=False,
    )
    for name, fn, args in [
        ("queries", check_queries, (container, store)),
        ("documents", check_documents, (store, container.catalog)),
        ("api", check_api, (app, container.catalog, facts)),
    ]:
        print(name, flush=True)
        report[name] = fn(*args)
        print(report[name], flush=True)
    return report


if __name__ == "__main__":
    logging.getLogger("neo4j").setLevel(logging.ERROR)
    prepare()
    with temporary_database() as store:
        report = run_checks(store, import_candidate(store))
    report["temporary_database_removed"] = True
    (BASE / "integration").mkdir(exist_ok=True)
    save(BASE / "integration" / "checks.json", report)
