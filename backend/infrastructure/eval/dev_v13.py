"""Read-only v1.3 development inputs. Never accepts an arbitrary pool or training file."""

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from backend.infrastructure.graph.formula import parse_formula
from backend.infrastructure.ingestion.llm_extraction.schemas import (
    CANONICAL_UNITS,
    MeasurementRecord,
)

ROOT = Path(__file__).resolve().parents[3]
P0 = ROOT / "outputs/eval/v1.3/inputs/P0"
POOL_SHA = "cc9bec03c23d29b6c9ac00b76d999828cf36d70d34a0be8190e0440853e1c0c6"
PROFILE = ROOT / "config/retrieval-full.json"
REGISTRY = ROOT / "data/processed/corpus_registry.jsonl"
GOLD = [
    ROOT / f"data/gold/{k}.csv" for k in ("papers", "materials", "measurements", "figure_types")
]
FIELDS = (
    "current_density_mA_g",
    "c_rate",
    "voltage_low_V",
    "voltage_high_V",
    "cycle_number",
    "temperature_C",
)
PROPS = ("specific_capacity", "capacity_retention")


def check(condition, key):
    if not condition:
        raise ValueError(f"v1.3 development input mismatch: {key}")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def csv_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def normalized_key(s):
    normalized = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s or "").casefold())
    return hashlib.sha256(normalized.encode()).hexdigest()


def allowlist(meta, gold):
    selected = {}
    counts = {
        k: Counter(x[k] for x in meta)
        for k in ("paper_id", "cluster", "pdf_sha256", "doi_key", "title_key")
    }
    for x in meta:
        if x["pool"] != "A":
            continue
        p = x["paper_id"]
        check(
            not x["reason"]
            and p not in gold
            and all(x[k] and c[x[k]] == 1 for k, c in counts.items()),
            p,
        )
        selected[p] = x
    return selected


def sources():
    pool = P0 / "pools.csv"
    check(sha(pool) == read(P0 / "freeze.json")["pool_sha256"] == POOL_SHA, "P0 pool")
    selected = allowlist(
        list(csv_rows(pool)), {r["paper_id"] for path in GOLD for r in csv_rows(path)}
    )
    check(len(selected) == 40, "A size")
    registry = {}
    for r in rows(REGISTRY):
        p = r["paper_id"]
        if p in selected:
            m = selected[p]
            check(
                p not in registry
                and not r["duplicate_of"]
                and r["sha256"] == m["pdf_sha256"]
                and normalized_key(r["title"]) == m["title_key"]
                and normalized_key(r["doi"]) == m["doi_key"],
                p,
            )
            registry[p] = r
    check(registry.keys() == selected.keys(), "registry")
    return registry


def graph_files():
    profile = read(PROFILE)
    graph = ROOT / profile["graph"]
    manifest = graph / "manifest.json"
    check(profile["graph_enabled"] and sha(manifest) == profile["graph_manifest_sha256"], "graph")
    nodes = graph / "nodes.jsonl"
    check(sha(nodes) == read(manifest)["output_sha256"][nodes.name], "nodes")
    return manifest, nodes


def pair(n):
    raw = n["source_record_json"]
    src = MeasurementRecord.model_validate_json(raw)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    key = n["id"]
    check(
        digest == n["source_record_sha256"]
        and all(
            getattr(src, k) == n[k]
            for k in ("paper_id", "property", "value", "unit", "material_mention")
        ),
        key,
    )
    check(
        n["data_origin"] == "pdf_model"
        and src.model_row is not None
        and src.unit == CANONICAL_UNITS[src.property],
        key,
    )
    patch = json.loads(n.get("recovery_json", "{}"))
    if patch:
        check(patch["measurement_id"] == key and patch["source_record_sha256"] == digest, key)
    changes = patch.get("fields", {})
    for k, v in changes.items():
        check(
            k in (*FIELDS, "temperature_label", "environment_label")
            and v["pages"]
            and getattr(src, k, None) is None
            and v["value"] == n[k]
            and v["value"] is not None,
            key,
        )
    before = {k: getattr(src, k) for k in FIELDS}
    after = {k: changes[k]["value"] if k in changes else before[k] for k in FIELDS}
    check(all(n.get(k) == after[k] for k in FIELDS), key)
    return dict(
        id=key,
        paper=src.paper_id,
        sample=n["sample_key"],
        material=src.material_mention,
        formula=src.formula,
        property=src.property,
        y=src.value,
        unit=src.unit,
        page=src.evidence_page,
        source_sha256=digest,
        cell=src.cell_type,
        before=before,
        after=after,
        changes=changes,
    )


def measurements(registry, nodes):
    seen = set()
    for n in rows(nodes):
        if (
            n.get("paper_id") not in registry
            or n["_label"] != "Measurement"
            or n["property"] not in PROPS
        ):
            continue
        check(n["id"] not in seen, n["id"])
        seen.add(n["id"])
        yield pair(n)


def composition(formula):
    # Remove only unambiguous stacking prefixes, retaining the original formula in the ledger.
    parsed = parse_formula(re.sub(r"^(?:P2|O3|P3)[-–−]", "", formula or ""))
    if not parsed:
        return None
    total = sum(parsed.composition.values())
    return {f"el_{k}": v / total for k, v in parsed.composition.items() if v > 0}


def composition_groups(data):
    """Merge scaled formulas, rounded stoichiometries and aliases of the same sample."""
    parent = list(range(len(data)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, x in enumerate(data):
        for j in range(i):
            y = data[j]
            a, b = x["elements"], y["elements"]
            if (x["paper"], x["sample"]) == (y["paper"], y["sample"]) or (
                a.keys() == b.keys() and all(abs(a[k] - b[k]) <= 0.005 for k in a)
            ):
                parent[root(i)] = root(j)
    return [data[root(i)]["id"] for i in range(len(data))]
