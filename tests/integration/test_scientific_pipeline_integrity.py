"""Cross-stage regressions. Synthetic inputs only, no external services."""

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from backend.infrastructure.graph.condition_backfill import backfill_graph
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord
from backend.infrastructure.ml.dataset import build_table
from backend.infrastructure.research.answering import AnswerService
from backend.infrastructure.research.planning import PlannerService
from backend.infrastructure.research.retrieval import _combine_documents
from backend.infrastructure.research.verification import _local_verification_documents
from backend.infrastructure.retrieval.structured_search import fuse
from backend.workflows.research.contracts import RetrievedContext
from backend.workflows.research.nodes.answer_retry import classify_retry_failure


@pytest.mark.parametrize(
    ("paper", "quote", "located", "expected"),
    [
        ("P", "NVP delivered 120 mAh/g in the voltage window 2–4 V.", True, True),
        ("P", "NVP delivered 120 mAh/g in the voltage window 2–4 V.", False, False),
        ("Q", "NVP delivered 120 mAh/g in the voltage window 2–4 V.", True, False),
        ("P", "NVP delivered 120 mAh/g. LFP used the voltage window 2–4 V.", True, False),
        ("P", "NVP delivered 120 mAh/g while LFP used the voltage window 2–4 V.", True, False),
        ("P", "NVP delivered 120 mAh/g and LFP used the voltage window 2–4 V.", True, False),
        ("P", "NVP delivered 120 mAh/g in the voltage window 2–4 V at 5C.", True, False),
        ("P", "NVP-2 delivered 120 mAh/g in the voltage window 2–4 V.", True, False),
        ("P", "NVP delivered 112 mAh/g in the voltage window 2–4 V.", True, False),
    ],
)
def test_window_is_bound_to_its_measurement(paper, quote, located, expected):
    nodes = {
        "m": dict(
            _key="m",
            paper_id="P",
            material_mention="NVP",
            value=120,
            property="specific_capacity",
            unit="mAh/g",
            c_rate=1,
        ),
        "e": dict(paper_id=paper, quotes=[quote]),
    }
    edges = [dict(source="m", target="e", relation="SUPPORTED_BY", quote=quote)]
    out, log = backfill_graph(nodes, edges, (lambda *_: {"page": 1}) if located else None)
    assert bool(log[0]["changed_fields"]) is expected
    assert out["m"].get("voltage_high_V") == (4 if expected else None)


def test_planner_keeps_formula_next_to_chinese_text():
    planner = PlannerService(SimpleNamespace(is_configured=lambda _: False))
    plan = planner.plan(query="材料Na3V2(PO4)3在1 C下的容量是多少？", messages=[])
    assert "Na3V2(PO4)3" in plan.entities
    assert "Nature" not in planner.plan(query="Nature reported what?", messages=[]).entities


def doc(paper="P", text="120 mAh/g", **metadata):
    return Document(page_content=text, metadata=dict(paper_id=paper, chunk_id="same", **metadata))


def test_retrieval_preserves_paper_scope_and_one_vote_per_channel():
    a, b = doc(), doc("Q")
    assert len(_combine_documents([[a], [b]], limit=2)) == 2
    docs = fuse([[a, a, b], [b]])
    assert [d.metadata["paper_id"] for d in docs] == ["Q", "P"]
    assert docs[1].metadata["rrf"] == pytest.approx(1 / 61)


@pytest.mark.parametrize("flag", ["numeric_use_allowed", "measurement_eligible"])
def test_regular_documents_cannot_bypass_evidence_flags(flag):
    blocked = doc(modality="table", **{flag: False})
    context = RetrievedContext(documents=[blocked, doc("Q")])
    assert _local_verification_documents(context) == [doc("Q")]
    block = AnswerService(None, enable_llm=False)._evidence_block([blocked])
    assert "qualitative" in block.lower() and "120 mAh/g" in block


def test_retry_requires_valid_anchor_for_every_failed_claim():
    claim = dict(verdict="not_supported", failure_type="answer_correctable", evidence_ids=[1])
    report = dict(
        judge_mode="llm_judge",
        confidence=0.9,
        unique_sources=1,
        claim_verdicts=[claim, dict(claim, evidence_ids=[])],
    )
    assert not classify_retry_failure(report, [doc()])["retry"]


def test_training_table_requires_positive_grounding_except_explicit_gold():
    records = [
        MeasurementRecord(
            paper_id=str(i),
            material_mention="NVP",
            formula="Na3V2(PO4)3",
            property="specific_capacity",
            unit="mAh/g",
            value=120,
            source=source,
            grounding_status=status,
        )
        for i, (source, status) in enumerate(
            [("llm:x", ""), ("", ""), ("gold", ""), ("llm:x", "pass")]
        )
    ]
    table = build_table(records, [], property_name="specific_capacity")
    assert list(table.groups) == ["2", "3"]
    assert table.dropped["ungrounded"] == 2


def test_location_only_citation_cannot_swallow_graph_measurement():
    from backend.infrastructure.retrieval.citations import append_graph_citations

    plain = {"paper_id": "P", "chunk_id": "same", "modality": "text"}
    graph = doc(measurement_id="m1", modality="text")
    result = append_graph_citations([plain], [graph, graph])
    assert [entry.get("measurement_id") for entry in result] == [None, "m1"]
