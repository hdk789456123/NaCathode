"""Synthetic regression cases for evidence retained by the final workflow."""

import json
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from backend.domain.citation import Citation
from backend.infrastructure.research.planning import PlanSchema
from backend.infrastructure.research.verification import RegistryJudgeAdapter, VerificationService
from backend.infrastructure.verification.runtime import VerificationRuntimeSettings
from backend.workflows.research.contracts import AnswerDraft, RetrievedContext
from backend.workflows.research.nodes.finalize import make_finalize_node
from backend.workflows.research.nodes.memory import make_remember_memory_node
from backend.workflows.research.nodes.verify import make_verify_node


def run_check(*, score, failure, replacement=None):
    text = "Sodium capacity improves."
    original = RetrievedContext(
        documents=[
            Document(page_content="Sodium capacity improves.", metadata={"source_name": "source"})
        ],
        citations=[Citation(source_name="source", page=4, chunk_id="test-1")],
    )
    calls = []
    saved = []

    class Registry:
        def is_configured(self, role):
            return True

        def get(self, role, **options):
            return self

        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "score": score,
                        "reason": "合成测试",
                        "failure_type": failure,
                        "evidence_ids": [1],
                    }
                )
            )

    class Retrieval:
        count = 0

        def retrieve(self, **kwargs):
            self.count += 1
            return replacement

    retriever = Retrieval()
    runtime = VerificationRuntimeSettings(
        self_rag_enabled=False,
        self_rag_max_reflections=0,
        crag_enabled=True,
        crag_confidence_high=0.9,
        crag_confidence_low=0.3,
        llm_judge_enabled=True,
    )
    if replacement is not None:
        original.documents[0].page_content = "Independent evidence."
    service = VerificationService(
        runtime, retriever=retriever, judge=RegistryJudgeAdapter(Registry())
    )
    state = dict(
        query="What is reported?",
        plan_draft=PlanSchema(),
        retrieved_context=original,
        user_id="local-test",
        answer_draft=AnswerDraft(text=text, result={"answer": text}),
    )
    state.update(make_verify_node(service)(state))
    state.update(make_finalize_node()(state))
    memory = SimpleNamespace(remember_answer=lambda **kwargs: saved.append(kwargs))
    make_remember_memory_node(memory)(state)
    assert len(calls) == 1
    assert retriever.count == int(replacement is not None)
    assert state["final_answer"].result["answer"] == text
    return state["final_answer"], saved


@pytest.mark.parametrize("ineligible_only", [False, True])
def test_empty_crag_does_not_drop_citations_used_for_judging(ineligible_only):
    docs = (
        [Document(page_content="Supplementary diagram", metadata={"numeric_use_allowed": False})]
        if ineligible_only
        else []
    )
    result, _ = run_check(score=1, failure=None, replacement=RetrievedContext(documents=docs))
    assert result.crag["refined_docs_count"] == 0
    assert [(c.source_name, c.page, c.chunk_id) for c in result.citations] == [
        ("source", 4, "test-1")
    ]


@pytest.mark.parametrize(
    "failure", ["condition_mismatch", "same_source_conflict", "topic_mismatch"]
)
def test_conflicting_judge_fields_cannot_produce_high_trust_or_memory(failure):
    result, saved = run_check(score=1, failure=failure)
    assert result.trust_report.confidence_level == "low"
    assert not result.trust_report.answer_supported
    assert result.trust_report.confidence is None
    assert not saved


def test_consistent_positive_judge_remains_high():
    result, saved = run_check(score=1, failure=None)
    assert result.trust_report.confidence_level == "high"
    assert len(saved) == 1
