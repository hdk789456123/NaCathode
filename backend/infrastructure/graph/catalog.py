"""Bound v2 graph views. Keep measurement identity and provenance across UI and export."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from backend.domain.graph import GraphData
from backend.infrastructure.graph.kg_store import _graphml_safe
from backend.infrastructure.graph.serializer import export_d3, export_graphml
from backend.infrastructure.graph.v2_retrieval import _load_snapshot, _stamp

_MATCH = """
MATCH (m:Material)-[:HAS_MEASUREMENT]->(x:Measurement)
WHERE $q = '' OR any(s IN [m.label, m.canonical, m.formula, x.material_mention, x.paper_id]
  + CASE WHEN x.data_origin = 'pdf_model' THEN [] ELSE coalesce(m.mentions, []) END WHERE toLower(s) CONTAINS $q)
RETURN m.material_id AS material, x.measurement_id AS measurement
ORDER BY measurement LIMIT 14
"""


class Catalog:
    def __init__(self, directory: Path, reader=None):
        self.directory = directory
        self.reader = reader

    @property
    def snapshot(self):
        d = self.directory.resolve()
        aliases = d.parent / "aliases.csv"
        return _load_snapshot(
            str(d),
            _stamp(d / "nodes.jsonl"),
            _stamp(d / "edges.jsonl"),
            str(aliases),
            _stamp(aliases) if aliases.is_file() else None,
        )

    def _exact_sample(self, q):
        # A complete sample name takes precedence over incidental substring matches.
        return bool(q) and any(q == name.lower() for name in self.snapshot.source_samples)

    def _local_pairs(self, q):
        g = self.snapshot
        exact = self._exact_sample(q)

        def matches(value):
            text = str(value or "").lower()
            return q == text if exact else q in text

        for mid, m in g.nodes.items():
            if m["_label"] != "Material":
                continue
            group_match = not q or any(matches(m.get(k)) for k in ("label", "canonical", "formula"))
            alias_match = any(matches(t) for t in (m.get("mentions") or []))
            for e in g.outgoing.get(mid, []):
                if e["relation"] != "HAS_MEASUREMENT":
                    continue
                x = g.nodes[e["target"]]
                match = group_match or (alias_match and x.get("data_origin") != "pdf_model")
                if match or any(matches(x.get(k)) for k in ("material_mention", "paper_id")):
                    yield mid, e["target"]

    def _pairs(self, q):
        from heapq import nsmallest

        if self.reader is not None:
            try:
                query = _MATCH.replace("CONTAINS $q", "= $q") if self._exact_sample(q) else _MATCH
                rows = self.reader.read(query, {"q": q})
                pairs = [
                    ("Material:" + r["material"], "Measurement:" + r["measurement"]) for r in rows
                ]
                g = self.snapshot
                if pairs and all(
                    any(
                        e["target"] == x and e["relation"] == "HAS_MEASUREMENT"
                        for e in g.outgoing.get(m, [])
                    )
                    for m, x in pairs
                ):
                    return pairs, "Neo4j"
            except Exception:
                logging.getLogger(__name__).warning("Neo4j unavailable, using bound snapshot")
        # Match Cypher ORDER BY measurement LIMIT 14 even when file order differs.
        return nsmallest(14, self._local_pairs(q), key=lambda pair: pair[1]), "snapshot"

    def get_graph_data(self, *, refresh=False, q=""):
        import networkx as nx

        g = self.snapshot
        pairs, origin = self._pairs(q.strip().lower())
        view = nx.DiGraph()
        for mid, xid in pairs:
            view.add_edge(mid, xid, relation="HAS_MEASUREMENT")
            for edge in g.outgoing.get(xid, []):
                if edge["relation"] != "SUPPORTED_BY":
                    continue
                eid = edge["target"]
                view.add_edge(xid, eid, relation="SUPPORTED_BY")
                for ref in g.outgoing.get(eid, []):
                    if ref["relation"] == "FROM":
                        view.add_edge(eid, ref["target"], relation="FROM")
        details = {}
        for key in view:
            n = g.nodes[key]
            kind, color = {
                "Material": ("material", "#4f9cf9"),
                "Measurement": ("property", "#f97316"),
                "Publication": ("source", "#22c55e"),
                "Evidence": ("evidence", "#a855f7"),
            }[n["_label"]]
            label = n.get("label") or n.get("title") or n.get("chunk_id") or key
            if kind == "property":
                label = f"{n['value']} {n['unit']}"
            view.nodes[key].update(label=label, type=kind, color=color)
            details[key] = {
                k: str(n[k])[:480]
                for k in (
                    "formula",
                    "family",
                    "paper_id",
                    "doi",
                    "material_mention",
                    "property",
                    "c_rate",
                    "current_density_mA_g",
                    "cycle_number",
                    "voltage_low_V",
                    "voltage_high_V",
                    "temperature_C",
                    "temperature_label",
                    "environment_label",
                    "grounding_status",
                    "claim_support",
                    "modality",
                    "chunk_id",
                )
                if n.get(k) is not None
            }
        payload = export_d3(view)
        for node in payload["nodes"]:
            node["details"] = details[node["id"]]
        return GraphData(**payload, origin=origin, version=self.directory.name)

    def export_graphml(self):
        import networkx as nx

        graph = nx.MultiDiGraph()
        g = self.snapshot
        for key, row in g.nodes.items():
            graph.add_node(key, **{k: _graphml_safe(v) for k, v in row.items() if k != "id"})
        for edges in g.outgoing.values():
            for edge in edges:
                graph.add_edge(
                    edge["source"],
                    edge["target"],
                    **{
                        k: _graphml_safe(v)
                        for k, v in edge.items()
                        if k not in ("source", "target")
                    },
                )
        return export_graphml(graph)

    def records(self):
        g = self.snapshot
        for key, n in g.nodes.items():
            if n["_label"] != "Measurement":
                continue
            source = json.loads(n.get("source_record_json") or "{}")
            yield {
                **source,
                **{k: v for k, v in n.items() if k not in ("source_record_json", "_key", "_label")},
                "snapshot_version": self.directory.name,
                "material_ids": [
                    e["source"]
                    for e in g.incoming.get(key, [])
                    if e["relation"] == "HAS_MEASUREMENT"
                ],
            }
