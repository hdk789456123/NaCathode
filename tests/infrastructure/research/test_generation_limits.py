import json
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AIMessageChunk

from backend.domain.chat import TaskType
from backend.infrastructure.diagnostics import capture_degradations
from backend.infrastructure.research.answering import AnswerService
from backend.infrastructure.research.planning import PlanSchema
from backend.infrastructure.research.verification import RegistrySelfRAGAdapter, VerificationService
from backend.workflows.research.contracts import RetrievedContext


@pytest.mark.parametrize("streaming", [False, True])
def test_truncated_answer_keeps_partial_text_and_has_low_confidence(streaming):
    class Model:
        def stream(self, messages):
            yield AIMessageChunk(content="已有内容")
            yield AIMessageChunk(content="", response_metadata={"finish_reason": "length"})
            yield AIMessageChunk(content="")

        def invoke(self, messages):
            assert not streaming
            return AIMessage(content="已有内容", response_metadata={"finish_reason": "length"})

    plan = PlanSchema(task_type=TaskType.FACT_QA)
    retrieved = RetrievedContext(documents=[Document(page_content="已有内容")])
    tokens = []
    with capture_degradations() as events:
        draft = AnswerService(SimpleNamespace(get=lambda role: Model())).answer(
            query="原理是什么？", plan=plan, retrieved=retrieved, messages=[],
            on_token=tokens.append if streaming else None,
        )
    assert draft.text.startswith("已有内容") and "截断" in draft.text
    assert draft.result["generation_truncated"] is True
    assert [e["code"] for e in events] == ["output_truncated"]
    if streaming:
        assert "".join(tokens) == draft.text
    outcome = VerificationService(SimpleNamespace()).verify(
        query="原理是什么？", answer=draft, retrieved=retrieved, plan=plan,
    )
    assert outcome.trust_report.confidence_level == "low"
    assert not outcome.trust_report.answer_supported and not outcome.revised_answer


def test_truncated_self_reflection_does_not_replace_answer_even_if_json_balanced():
    def invoke(messages):
        return AIMessage(content=json.dumps({"unsupported_claims": [], "revised_answer": "incomplete"}),
                         response_metadata={"finish_reason": "length"})

    adapter = RegistrySelfRAGAdapter(SimpleNamespace(
        is_configured=lambda role: True, get=lambda role, **kw: SimpleNamespace(invoke=invoke),
    ))
    with capture_degradations() as events:
        result = adapter.reflect(query="q", answer="original", documents=[Document(page_content="a")])
    assert result == ("original", [])
    assert [(e["component"], e["code"]) for e in events] == [("self_reflection", "output_truncated")]
