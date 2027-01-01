"""The same verified condition spans survive both graph retrieval entrances."""

import json

import pytest

from backend.domain.citation import Citation
from backend.infrastructure.graph.kg_store import write_graph_files
from backend.infrastructure.graph.source_measurements import SourceMeasurementGraphBuilder
from backend.infrastructure.graph.v2_retrieval import graph_v2_retrieve
from backend.infrastructure.retrieval.citations import build_graph_citations
from backend.workflows.research.nodes.graph_query import row_to_document

QUOTE = "ABC delivered 135 mAh/g at 1 C."
PROOF = dict(
    page=2,
    quote="ABC was cycled between 1.8 and 4.3 V.",
    fields=["voltage_low_V", "voltage_high_V"],
)


def build():
    row = dict(
        paper_id="P122",
        material_mention="ABC",
        formula="NaMnO2",
        property="specific_capacity",
        value=135,
        unit="mAh/g",
        chunk_id="page6",
        evidence_quote=QUOTE,
        evidence_page=6,
        grounding_status="pass",
        extraction_run_id="run",
        source="llm:test:extract_pdf_v3",
        voltage_low_V=1.8,
        voltage_high_V=4.3,
        c_rate=1,
        condition_evidence=[PROOF],
        cell_type="half",
    )
    b = SourceMeasurementGraphBuilder(graph_version="test")
    b.add_publication("P122", title="Test paper")
    mid = b.add_source_measurement(row, source_input_sha256="a" * 64, source_line_number=1)
    result = dict(b.graph.nodes[mid], evidence=QUOTE, chunk_id="page6", page=None)
    return b, result


def test_both_paths_keep_separate_evidence_and_pages(tmp_path):
    b, row = build()
    write_graph_files(b.graph, tmp_path)
    docs = graph_v2_retrieve("《Test paper》样品 ABC 容量", graph_dir=tmp_path)[0]
    assert len(docs) == 1
    for d in [*docs, row_to_document(row, 0, "template")]:
        assert d.metadata.get("page") == 6 and d.metadata["evidence_quote"] == QUOTE
        assert d.metadata["condition_evidence"] == [PROOF]
        assert PROOF["quote"] in d.page_content and d.page_content.count(QUOTE) == 1
        assert "source_record_json" not in d.metadata
        c = Citation.model_validate(build_graph_citations([d])[0])
        assert c.cell_type == "half" and "cell_type=half" in d.page_content
        assert c.page == 6 and c.model_dump()["condition_evidence"] == [PROOF]


@pytest.mark.parametrize(
    "delta",
    [
        dict(voltage_high_V=4.5),
        dict(c_rate=2),
        dict(material_mention="XYZ"),
        dict(paper_id="P125"),
        dict(value=137),
        dict(evidence="wrong"),
        dict(chunk_id="other"),
        dict(source_record_sha256="b" * 64),
        dict(page=9),
        dict(cell_type="full"),
        dict(grounding_status="partial"),
        dict(measurement_identity="legacy"),
    ],
)
def test_inconsistent_source_row_cannot_supply_a_condition(delta):
    _, row = build()
    d = row_to_document(row | delta, 0, "template")
    assert not d.metadata.get("condition_evidence") and PROOF["quote"] not in d.page_content


def test_tampered_payload_cannot_supply_a_condition():
    _, row = build()
    original = json.loads(row["source_record_json"])
    original["condition_evidence"][0]["page"] = 5
    row["source_record_json"] = json.dumps(original)
    assert not row_to_document(row, 0, "template").metadata.get("condition_evidence")
