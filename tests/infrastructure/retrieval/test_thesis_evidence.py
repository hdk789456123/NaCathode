"""Local, synthetic checks of source attribution and quantitative follow-ups."""

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from backend.domain.citation import Citation
from backend.domain.query_understanding import resolve_followup
from backend.domain.trust import ClaimVerdict, TrustReport
from backend.infrastructure.research.answering import AnswerService
from backend.infrastructure.research.verification import _lookup_flags


@pytest.mark.parametrize(
    "name", ["ABC-500", "NP0.65MO", "XYC@5-nm MnO2", "XYZ–F", "ABC", "Na3V2(PO4)3"]
)
def test_sample_code_inherits_without_old_current(name):
    text = resolve_followup(
        "它在 2 C 呢？", [HumanMessage(content=f"{name} 在 100 mA/g 下的比容量？")]
    )
    assert name in text and "比容量" in text and "100 mA/g" not in text


def test_ambiguous_codes_and_changed_sample():
    for prior, query in [
        ("ABC 和 XYZ 的比容量", "它在 2 C 呢？"),
        ("ABC 的比容量", "那 XYZ 在 1 C 呢？"),
    ]:
        assert resolve_followup(query, [HumanMessage(content=prior)]) == query


def test_multipage_citation_numbers_follow_chunk_and_page():
    docs = [
        Document(page_content="Sample", metadata={"paper_id": "p", "chunk_id": chunk, "page": page})
        for chunk, page in [("a", 1), ("b", 2)]
    ]
    citations = [
        Citation(paper_id="p", chunk_id=chunk, page=page)
        for chunk, page in [("a", 1), ("a", 2), ("b", 2)]
    ]
    prompt = AnswerService(None)._evidence_block(docs, citations=citations)
    assert "[2] p.2" in prompt and "[3] source_name=" in prompt


@pytest.mark.parametrize(
    "text,level",
    [("文献未列出该项数值。[1]", "medium"), ("120 mAh/g [4]", "medium"), ("120 mAh/g [2]", "high")],
)
def test_support_is_distinct_from_lookup_completion(text, level):
    flags = _lookup_flags("样品的比容量是多少？", text, [Citation(), Citation()])
    report = TrustReport(
        answer_supported=True,
        confidence=1,
        judge_mode="llm_judge",
        claim_verdicts=[ClaimVerdict(claim=text, verdict="supported", evidence_ids=[1])],
        **flags,
    )
    assert report.confidence_level == level


def test_direct_publication_citation_is_accepted():
    flags = _lookup_flags(
        "ABC 的比容量是多少？", "120 mAh/g，见 P0001。", [Citation(paper_id="P0001")]
    )
    assert not any(flags.values())


def test_cycle_constraint_is_replaced_without_losing_the_subject():
    text = resolve_followup(
        "它在第 70 圈呢？", [HumanMessage(content="XYZ-5 在 −20 °C 的首圈放电比容量？")]
    )
    assert "XYZ-5" in text and "−20 °C" in text and "首圈" not in text and "70 圈" in text


def test_same_page_measurements_have_distinct_references():
    from backend.infrastructure.retrieval.citations import document_references

    sources = [
        Citation(paper_id="p", page=4, chunk_id="x", measurement_id=k) for k in ("first", "second")
    ]
    doc = Document(
        page_content="data",
        metadata={"paper_id": "p", "page": 4, "chunk_id": "x", "measurement_id": "second"},
    )
    assert document_references(doc, sources) == {"4": 2}


def test_condition_value_is_not_a_capacity_answer():
    flags = _lookup_flags("样品在 4 V 下的比容量是多少？", "电压上限 4 V [1]", [Citation()])
    assert flags == {"numeric_result_missing": True, "citation_issue": False}
