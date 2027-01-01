"""Build an isolated Neo4j import candidate from the frozen PDF graph and G3 deltas."""

from pathlib import Path
import hashlib, json, shutil, tempfile
from collections import defaultdict, Counter
from backend.infrastructure.graph.kg_builder import GraphData
from backend.infrastructure.graph.kg_store import write_graph_files, graph_statistics
from backend.infrastructure.graph.ontology import RELATIONSHIPS
from backend.infrastructure.ingestion.llm_extraction.schemas import CONDITION_FIELDS
from backend.infrastructure.retrieval.release import (
    require_release,
    CONTEXT_VERSION,
    POSTPROCESS_VERSION,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/stage4-v6"
DEST = BASE / "neo4j-g3-rc1"


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open(encoding="utf8") as f:
        yield from map(json.loads, f)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def save(path, x):
    path.write_text(json.dumps(x, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def load_graph(path):
    g = GraphData()
    for n in rows(path / "nodes.jsonl"):
        key = n.pop("id")
        check(key == n["_label"] + ":" + n["_key"] and key not in g.nodes, key)
        g.nodes[key] = n
    for e in rows(path / "edges.jsonl"):
        a, k, b = (e.pop(f) for f in ("source", "relation", "target"))
        check(
            (a, k, b) not in g.edges
            and RELATIONSHIPS[k] == (g.nodes[a]["_label"], g.nodes[b]["_label"]),
            k,
        )
        g.edges[a, k, b] = e
    return g


def overlay(key, n, view, changes):
    raw = n["source_record_json"]
    src = json.loads(raw)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    check(
        key == view["measurement_id"]
        and digest == n["source_record_sha256"] == view["source_record_sha256"],
        key,
    )
    for f in CONDITION_FIELDS:
        check(n.get(f) == src.get(f), f)
    patch = {}
    for d in changes:
        f = d.get("destination", d["field"])
        value = d["recovered"]
        check(
            d["measurement_id"] == key
            and d["paper_id"] == n["paper_id"]
            and d["source_record_sha256"] == digest
            and d["original"] is None
            and d["evidence"],
            key,
        )
        check(
            f not in patch
            and n.get(f) is None
            and value is not None
            and f in (*CONDITION_FIELDS, "temperature_label", "environment_label"),
            f,
        )
        if f in CONDITION_FIELDS:
            check(type(value) in (int, float) and src.get(f) is None, f)
            src[f] = value
        else:
            check(view.get(f) == value and src.get("temperature_C") is None, f)
        patch[f] = dict(
            value=value,
            reported=d.get("reported"),
            pages=sorted({a["page"] for a in d["evidence"]}),
            reason=d["reason"],
        )
    check(
        src == view["record"]
        and set(view["derived_fields"]) == set(patch).intersection(CONDITION_FIELDS),
        key,
    )
    check(all((f in patch) == (f in view) for f in ["temperature_label", "environment_label"]), key)
    if patch:
        n.update({f: a["value"] for f, a in patch.items()})
        n["recovery_json"] = json.dumps(
            dict(measurement_id=key, source_record_sha256=digest, fields=patch),
            sort_keys=True,
            ensure_ascii=False,
        )
    return patch


def prepare():
    s = BASE / "snapshot"
    v = BASE / "g3-final"
    manifest = read(s / "manifest.json")
    for name, h in manifest["output_sha256"].items():
        check(sha(s / name) == h, name)
    report = read(v / "report.json")
    for name in ["changes.jsonl", "view.jsonl"]:
        check(sha(v / name) == report["sha256"][name], name)
    check(
        sha(v / "view.jsonl") == read(v / "verification.json")["output_sha256"], "G3 verification"
    )
    info = read(s / "kg_stats.json")["source_selection"]
    index = ROOT / read(ROOT / "config/retrieval-full.json")["index"]
    index_binding = require_release(index)
    check(
        info["structured_manifest_sha256"] == index_binding["structured_manifest_sha256"]
        and info["structured_context_version"] == CONTEXT_VERSION
        and info["postprocess_version"] == POSTPROCESS_VERSION,
        "corpus mismatch",
    )
    excluded = read(ROOT / "config/pdf-extraction-exclusions.json")
    registry = {
        a["paper_id"]: a["sha256"] for a in rows(ROOT / "data/processed/corpus_registry.jsonl")
    }
    check(
        sorted(excluded) == info["missing_complete_paper_ids"] == manifest["excluded"] == ["P0644"]
        and all(registry[p] == h for p, h in excluded.items()),
        "exclusions",
    )
    sources = ["condition-changes.jsonl", "g3-auto/changes.jsonl", "g3-final/changes.jsonl"]
    changes = defaultdict(list)
    for file in sources:
        for d in rows(BASE / file):
            check(registry[d["paper_id"]] == d["pdf_sha256"], file)
            changes[d["measurement_id"]].append(d)
    g = load_graph(s)
    totals = Counter()
    check(len(g.nodes) == 43010 and len(g.edges) == 101496, "graph size")
    check(not any("Publication:" + p in g.nodes for p in excluded), "excluded paper")
    for n in g.nodes.values():
        if "graph_version" in n:
            n["graph_version"] = DEST.name
    measurements = ((k, n) for k, n in g.nodes.items() if n["_label"] == "Measurement")
    for (key, n), view in zip(measurements, rows(v / "view.jsonl"), strict=True):
        patch = overlay(key, n, view, changes.pop(key, []))
        totals.update(patch.keys())
    check(
        not changes
        and sum(totals[f] for f in CONDITION_FIELDS) == 73
        and sum(totals.values()) == 812,
        "delta count",
    )
    bindings = {
        name: sha(BASE / name)
        for name in [
            *sources,
            "snapshot/manifest.json",
            "g3-final/view.jsonl",
            "g3-final/report.json",
        ]
    }
    if DEST.exists():
        prev = read(DEST / "manifest.json")
        check(
            prev["inputs"] == bindings and prev["builder_sha256"] == sha(Path(__file__)),
            "different candidate exists",
        )
        for name, h in prev["output_sha256"].items():
            check(sha(DEST / name) == h, name)
        print("Verified existing candidate", DEST)
        return
    with tempfile.TemporaryDirectory(dir=BASE) as temp:
        d = Path(temp) / DEST.name
        write_graph_files(g, d)
        shutil.copyfile(s / "candidate_pages.jsonl", d / "candidate_pages.jsonl")
        save(d / "kg_stats.json", graph_statistics(g))
        with (d / "recovery.jsonl").open("x") as out:
            for file in sources:
                for x in rows(BASE / file):
                    out.write(json.dumps(x, ensure_ascii=False) + "\n")
        save(
            d / "manifest.json",
            dict(
                version=DEST.name,
                scope="isolated_system_integration",
                inputs=bindings,
                builder_sha256=sha(Path(__file__)),
                **index_binding,
                corpus_complete=False,
                excluded=excluded,
                structured_context_version=CONTEXT_VERSION,
                postprocess_version=POSTPROCESS_VERSION,
                measurement_policy="pdf_direct",
                grounded_only=False,
                measurements_pdf=30852,
                base=30547,
                supplement=305,
                recovered=totals,
                output_sha256={p.name: sha(p) for p in d.iterdir()},
            ),
        )
        d.rename(DEST)
    print(DEST, totals)


if __name__ == "__main__":
    prepare()
