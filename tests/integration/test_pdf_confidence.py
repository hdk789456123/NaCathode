"""PDF review tiers are kept separate through export, graph, and hybrid search."""

import hashlib
import json
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from backend.domain.citation import Citation
from backend.infrastructure.graph.kg_builder import KnowledgeGraphBuilder
from backend.infrastructure.graph.kg_store import write_graph_files
from backend.infrastructure.graph.source_measurements import SourceMeasurementGraphBuilder
from backend.infrastructure.graph.v2_retrieval import graph_v2_retrieve
from backend.infrastructure.ingestion.llm_extraction.pdf_input import PDF_VERSION
from backend.infrastructure.ingestion.llm_extraction.runner import (
    POSTPROCESS_VERSION,
    PaperResult,
    write_run_outputs,
)
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord
from backend.infrastructure.retrieval import structured_search as search
from backend.infrastructure.retrieval.candidate_pages import (
    bind_candidate_pages,
    write_candidate_pages,
)
from backend.infrastructure.retrieval.citations import build_graph_citations
from backend.workflows.research.nodes.graph_query import row_to_document


def example(level):
    return MeasurementRecord(
        paper_id="P122",
        material_mention="ABC",
        property="specific_capacity",
        unit="mAh/g",
        value={"high": 130, "medium": 141, "low": 155}[level],
        c_rate=1,
        evidence_page={"high": 1, "medium": 2, "low": 3}[level],
        chunk_id="pdf:original:page:1",
        evidence_quote="ABC delivered 130 mAh/g at 1 C.",
        grounding_status="pass" if level == "high" else "partial",
        review=dict(
            level=level,
            proposed=dict(c_rate=1, temperature_C=37),
            fields=dict(c_rate="verified", temperature_C="unverified"),
            risks=[] if level == "high" else ["sample_unresolved"],
            sample_binding="literal" if level == "high" else "unresolved",
        ),
    )


def test_grade_routing_and_graph_projection(tmp_path):
    records = [example(level) for level in ("high", "medium", "low")]
    paths = write_run_outputs(tmp_path, [PaperResult("P122", records, [])], {})
    assert json.loads(paths["manifest"].read_bytes())["confidence_counts"] == dict(
        high=1, medium=1, low=1
    )
    standard = KnowledgeGraphBuilder()
    standard.add_publication("P122", title="Test paper")
    source = SourceMeasurementGraphBuilder(graph_version="offline")
    for i, (key, r) in enumerate(
        zip(("grounded", "candidates", "review_only"), records, strict=True), 1
    ):
        assert MeasurementRecord.model_validate_json(paths[key].read_bytes()) == r
        assert standard.add_measurement(r) == (key == "grounded")
        mid = source.add_source_measurement(
            r.model_dump(), source_input_sha256="a" * 64, source_line_number=i
        )
        assert bool(mid) == (key == "grounded")
    row = next(n for n in standard.graph.nodes.values() if n["_label"] == "Measurement")
    assert json.loads(row["source_record_json"])["review"]["proposed"] == {}
    write_graph_files(standard.graph, tmp_path)
    docs = graph_v2_retrieve("《Test paper》样品 ABC 容量", graph_dir=tmp_path)[0]
    assert len(docs) == 1
    projected = row_to_document(
        dict(row, evidence=records[0].evidence_quote, chunk_id=records[0].chunk_id), 0, "template"
    )
    for doc in [*docs, projected]:
        c = Citation.model_validate(build_graph_citations([doc])[0])
        assert (
            c.page == 1
            and c.confidence_level == "high"
            and c.unverified_conditions == ["temperature_C"]
        )
        assert "37" not in doc.page_content and "未核实" in doc.page_content
        assert (
            "temperature_C" not in doc.metadata["conditions"]
            or doc.metadata["conditions"]["temperature_C"] is None
        )


def test_candidate_pages_only_route_to_original_corpus(tmp_path, monkeypatch):
    path = write_candidate_pages(tmp_path, [example(x) for x in ("high", "medium", "low")])
    assert json.loads(path.read_bytes()) == dict(paper="P122", page=2, sample="ABC")
    manifest = dict(
        postprocess_version=POSTPROCESS_VERSION,
        structured_context_version=PDF_VERSION,
        grounded_only=True,
        corpus_complete=True,
        structured_manifest_sha256="digest",
        output_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    docs = [
        Document(
            page_content="ABC original text",
            metadata=dict(paper_id=pid, page=n, chunk_id=f"{pid}-{n}"),
        )
        for pid, n in [("P122", 2), ("P122", 1), ("P999", 2)]
    ]
    with pytest.raises(ValueError, match="candidate pages"):
        bind_candidate_pages(tmp_path, "other", docs)
    service = search.StructuredRetrieval.__new__(search.StructuredRetrieval)
    service.candidate_pages = bind_candidate_pages(tmp_path, "digest", docs)
    service.parents = tmp_path / "test.sqlite3"
    service.parents.touch()
    service.expected = search.file_sha(service.parents)
    service.index = SimpleNamespace(search=lambda *a, **kw: [])
    service.bm25 = SimpleNamespace(search=lambda *a, **kw: [])
    service.predict = None
    service.budget, service.length = 4096, len
    monkeypatch.setattr(search, "expand", lambda db, docs, **kw: docs)
    monkeypatch.setattr(search, "source_citations", lambda docs: [])
    result = service.retrieve(query="样品 ABC 比容量")
    assert result.retrieved_by_tool["candidate_pages"] == [docs[0]]
    assert [d.page_content for d in result.documents] == ["ABC original text"]
    assert not service.retrieve(query="样品 ABC 比容量", mode="bm25").documents
    assert not service.retrieve(query="样品 ABCD 比容量").documents
    path.write_text("")
    with pytest.raises(ValueError, match="candidate pages"):
        bind_candidate_pages(tmp_path, "digest", docs)


def test_candidate_compound_label_has_priority_over_short_name():
    original = Document(page_content="AC cathode mixture")
    other = Document(page_content="AC powder")
    labels = {"AC": [other], "AC cathode mixture": [original]}
    assert search.candidate_chunks("样品 AC cathode mixture 的性能", labels) == [original]
    assert not search.candidate_chunks("样品 AC-1 的性能", labels)
