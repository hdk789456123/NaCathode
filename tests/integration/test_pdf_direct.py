"""Production PDF import keeps model claims independent of local evidence checks."""

import asyncio
import json

from backend.infrastructure.graph.kg_builder import KnowledgeGraphBuilder
from backend.infrastructure.graph.source_measurements import SourceMeasurementGraphBuilder
from backend.infrastructure.ingestion.llm_extraction import batch_file, pdf_input
from backend.infrastructure.ingestion.llm_extraction.config import ExtractionSettings
from backend.infrastructure.ingestion.llm_extraction.router import Chunk
from backend.infrastructure.ingestion.llm_extraction.runner import PaperInput, write_run_outputs


def test_pdf_batch_preserves_all_model_rows_without_local_review(tmp_path, monkeypatch):
    from backend.infrastructure.ingestion.llm_extraction import dual_evidence, runner

    def unexpected(*args, **kwargs):
        raise AssertionError("unexpected evidence filter")

    for name in ("ground_value", "plausibility", "exact_quote_chunk_ids", "dedupe_measurements"):
        monkeypatch.setattr(runner, name, unexpected)
    monkeypatch.setattr(dual_evidence, "verify", unexpected)
    settings = pdf_input.pdf_settings(ExtractionSettings(_env_file=None, model="qwen3.7-plus"))
    paper = PaperInput(
        "P122", "", structured_chunks=(Chunk("P122", 1, "text", "unrelated", "page1"),)
    )
    (key,) = pdf_input.plan([paper], {"P122": []}, settings)
    conditions = dict(
        c_rate=1,
        voltage_low_V=2,
        voltage_high_V=4.3,
        cycle_number=200,
        temperature_C=25,
        current_density_mA_g=100,
        raw="as reported",
    )
    proof = dict(page=1, quote="testing ...", fields=["raw", "voltage_low_V", "voltage_high_V"])
    row = dict(
        material_mention="ABC",
        property="capacity_retention",
        unit="%",
        value=125,
        evidence_page=1,
        evidence_quote="unmatched ...",
        conditions=conditions,
        condition_evidence=[proof],
        cell_type="half",
    )
    content = json.dumps(
        dict(
            materials=[dict(mention="ABC", formula="NaMnO2")],
            measurements=[row, row, dict(row, evidence_quote="", evidence_page=None)],
        )
    )
    data = {
        key: dict(
            choices=[dict(message=dict(content=content))],
            usage=dict(prompt_tokens=10, completion_tokens=3),
        )
    }
    replay = batch_file.replay_runner(data, settings, "test")
    (result,) = asyncio.run(replay.run([paper]))
    assert not data and not replay.stats.failed_papers
    assert len(result.measurements) == replay.stats.measurements_kept == 3
    assert not result.context_review
    graph = KnowledgeGraphBuilder(graph_version="demo")
    source = SourceMeasurementGraphBuilder(graph_version="test")
    for index, record in enumerate(result.measurements, 1):
        assert record.model_row == index and not record.grounding_status and record.review is None
        assert record.value == 125 and record.formula == "NaMnO2"
        assert all(getattr(record, k) == v for k, v in conditions.items() if k != "raw")
        assert record.reported_evidence == [proof] and record.conditions_raw == "as reported"
        assert graph.add_measurement(record)
        assert source.add_source_measurement(
            record.model_dump(), source_input_sha256="a" * 64, source_line_number=index
        )
    for builder in (graph, source):
        measurements = [r for r in builder.graph.nodes.values() if r["_label"] == "Measurement"]
        assert len(measurements) == 3
        assert all(
            not {"grounding_status", "claim_support", "confidence"}.intersection(r)
            for r in measurements
        )
    paths = write_run_outputs(
        tmp_path,
        [result],
        dict(replay.stats.as_dict(settings), prompt_version=settings.prompt_version),
    )
    assert len(paths["all"].read_text().splitlines()) == 3
    assert paths["grounded"].read_text() == ""
    manifest = json.loads(paths["manifest"].read_text())
    assert manifest["measurements_pdf"] == 3 and manifest["measurements_grounded"] == 0
    assert manifest["postprocess_version"] == "r2_pdf_direct_v6"


def test_pdf_export_retrieval_and_screen_do_not_assign_review_labels(tmp_path):
    from types import SimpleNamespace

    from backend.application.tasks.materials import ScreenRequest, screen
    from backend.infrastructure.graph.catalog import Catalog
    from backend.infrastructure.graph.kg_store import write_graph_files
    from backend.infrastructure.graph.v2_retrieval import _measurement_documents
    from backend.infrastructure.ingestion.llm_extraction.pdf_direct import pdf_result
    from backend.workflows.research.nodes.graph_query import row_to_document
    from scripts.build_kg import export_selected_run

    row = dict(
        material_mention="ABC",
        property="specific_capacity",
        value=130,
        unit="mAh/g",
        evidence_page=1,
        evidence_quote="ABC delivered 130 mAh/g.",
        conditions=dict(voltage_low_V=5, voltage_high_V=3),
    )
    content = json.dumps(
        dict(
            materials=[],
            measurements=[row, dict(row, evidence_quote=""), dict(row, evidence_page=99)],
        )
    )
    batch = SimpleNamespace(chunks=[Chunk("P122", 1, "text", "other", "page1")])
    result = pdf_result(
        PaperInput("P122", ""), batch, content, "llm:demo:extract_pdf_v3", "fixture"
    )
    graph = KnowledgeGraphBuilder(graph_version="demo")
    absent = {
        "grounding_status",
        "grounding_similarity",
        "plausibility",
        "review",
        "claim_support",
        "confidence",
        "confidence_level",
    }
    for r in result.measurements:
        assert absent.isdisjoint(r.model_dump())
        assert r.voltage_low_V == 5 and r.voltage_high_V == 3
        assert graph.add_measurement(r)
    assert (
        result.measurements[-1].reported_page == 99
        and result.measurements[-1].evidence_page is None
    )
    write_graph_files(graph.graph, tmp_path)
    catalog = Catalog(tmp_path)
    exports = list(catalog.records())
    assert len(exports) == 3 and all(absent.isdisjoint(x) for x in exports)
    mid = next(k for k in catalog.snapshot.nodes if k.startswith("Material:"))
    docs = _measurement_documents(catalog.snapshot, mid, tmp_path, None)
    assert len(docs) == 3
    assert {d.metadata["model_row"]: d.metadata["evidence_quote"] for d in docs} == {
        1: row["evidence_quote"],
        2: "",
        3: row["evidence_quote"],
    }
    for r in exports:
        node = dict(catalog.snapshot.nodes[r["id"]])
        node.pop("model_row")  # The frozen Cypher projection carries it inside source_record_json.
        if not r["evidence_quote"]:
            support = catalog.snapshot.outgoing[r["id"]][0]
            assert not any(catalog.snapshot.nodes[support["target"]]["quotes"])
        docs.append(
            row_to_document(
                dict(
                    node,
                    chunk_id=r["chunk_id"],
                    evidence=r["evidence_quote"],
                    claim_support=None,
                    confidence=None,
                    grounding_status=None,
                ),
                0,
                "template",
            )
        )
    assert all(d.metadata.get("model_row") and absent.isdisjoint(d.metadata) for d in docs)
    assert all("核验" not in d.page_content and "未核实" not in d.page_content for d in docs)
    shown = screen(catalog, ScreenRequest(property="specific_capacity"))
    assert shown["groups"][0]["total"] == 3 and "核验" not in shown["notice"]
    selected = tmp_path / "selected"
    export_selected_run(
        selected,
        [],
        result.measurements,
        dict(
            postprocess_version="r2_pdf_direct_v6",
            structured_manifest_sha256="digest",
            structured_context_version="pdf",
            paper_sources={"P122": "fixture"},
            corpus_complete=False,
            allow_legacy_runs=False,
        ),
    )
    assert not (selected / "predictions_grounded.jsonl").read_bytes()
    assert len((selected / "predictions.jsonl").read_text().splitlines()) == 3


def test_malformed_response_cannot_silently_lose_rows():
    import pytest

    from backend.infrastructure.ingestion.llm_extraction.pdf_direct import parse_pdf_output

    for payload in (
        "{",
        "[]",
        '{"materials":[]}',
        '{"materials":[],"measurements":[{"value":"not numeric"}]}',
    ):
        with pytest.raises(ValueError):
            parse_pdf_output(payload)


def test_pdf_aggregate_has_no_review_badge():
    from backend.infrastructure.retrieval.citations import build_graph_citations
    from backend.infrastructure.tools.graph_statistics import (
        AGGREGATE_SCHEMA,
        attest_fixed_query_statistics,
        is_statistics_document,
        statistics_document,
    )

    fields = dict(family="other", property="specific_capacity", unit="mAh/g")
    member = dict(
        **fields,
        measurement_id="m1",
        paper_id="P122",
        value=130,
        data_origin="pdf_model",
        evidence=None,
        source_record_sha256="b" * 64,
        grounding_status=None,
        current_density_mA_g=None,
        c_rate=1,
        voltage_low_V=None,
        voltage_high_V=None,
        cycle_number=None,
        temperature_C=None,
    )
    row = dict(
        **fields,
        aggregate_schema=AGGREGATE_SCHEMA,
        source_rows=[member],
        n=1,
        mean=130,
        min=130,
        max=130,
    )
    (item,) = attest_fixed_query_statistics([row])
    doc = statistics_document(item, 0, "template")
    assert is_statistics_document(doc)
    assert "claim_support" not in item and "claim_support" not in doc.metadata
    assert "unreviewed" not in doc.page_content
    assert not build_graph_citations([doc])[0].get("claim_support")


def test_recovered_condition_bound_to_original_pdf_measurement(tmp_path):
    from types import SimpleNamespace

    from backend.infrastructure.graph.catalog import Catalog
    from backend.infrastructure.graph.kg_store import write_graph_files
    from backend.infrastructure.graph.v2_retrieval import _measurement_documents
    from backend.infrastructure.ingestion.llm_extraction.pdf_direct import pdf_result
    from backend.workflows.research.nodes.graph_query import row_to_document

    batch = SimpleNamespace(chunks=[Chunk("P122", 1, "text", "ABC", "page1")])
    record = dict(
        material_mention="ABC",
        value=130,
        property="specific_capacity",
        unit="mAh/g",
        evidence_page=1,
        evidence_quote="ABC delivered 130 mAh/g.",
        conditions=dict(c_rate=1),
    )
    result = pdf_result(
        PaperInput("P122", ""),
        batch,
        json.dumps(dict(materials=[], measurements=[record])),
        "llm:demo:extract_pdf_v3",
        "fixture",
    )
    graph = KnowledgeGraphBuilder(graph_version="demo")
    assert graph.add_measurement(result.measurements[0])
    write_graph_files(graph.graph, tmp_path)
    snap = Catalog(tmp_path).snapshot
    mid = next(k for k in snap.nodes if k.startswith("Material:"))
    xid = next(k for k in snap.nodes if k.startswith("Measurement:"))
    x = snap.nodes[xid]
    patch = dict(
        measurement_id=xid,
        source_record_sha256=x["source_record_sha256"],
        fields={"temperature_C": dict(value=25, pages=[3], reported="25 °C")},
    )
    x.update(temperature_C=25, recovery_json=json.dumps(patch))
    (local,) = _measurement_documents(snap, mid, tmp_path, None)
    projected = dict(
        x,
        measurement_id=xid.split(":", 1)[1],
        chunk_id=result.measurements[0].chunk_id,
        evidence=record["evidence_quote"],
    )
    projected.pop("id")
    remote = row_to_document(projected, 0, "template")
    for doc in [local, remote]:
        assert doc.metadata["page"] == 1
        assert doc.metadata["condition_recovery"] == patch["fields"]
        assert "PDF 第 3 页" in doc.page_content
    for bad in [
        dict(patch, measurement_id="Measurement:other"),
        dict(patch, source_record_sha256="0" * 64),
        dict(patch, fields={"temperature_C": dict(value=25, pages=[0])}),
        dict(patch, fields={"temperature_C": dict(value=30, pages=[3])}),
        dict(patch, fields={**patch["fields"], "c_rate": dict(value=1, pages=[1])}),
    ]:
        doc = row_to_document(dict(projected, recovery_json=json.dumps(bad)), 0, "template")
        assert "condition_recovery" not in doc.metadata
