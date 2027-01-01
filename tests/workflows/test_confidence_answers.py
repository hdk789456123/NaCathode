"""Offline acceptance of the production confidence-answer workflow."""

from __future__ import annotations

import pytest

from backend.application.research_chat.dto import ResearchChatRequest
from backend.application.research_chat.events import DoneEvent
from backend.application.research_chat.presenter import to_chat_response, to_sse_frame
from backend.config.containers import Container
from backend.config.settings import AppSettings
from backend.domain.chat import TaskType
from backend.domain.trust import ClaimVerdict, TrustReport
from backend.infrastructure.research.answering import AnswerService
from backend.infrastructure.research.planning import PlanSchema
from backend.workflows.research.contracts import AnswerDraft, RetrievedContext, VerificationOutcome
from backend.workflows.research.graph import ResearchWorkflow
from backend.workflows.research.policies.evidence import EvidencePolicySettings


class Planner:
    def plan(self, **kwargs):
        return PlanSchema(
            task_type=TaskType.FACT_QA,
            sub_tasks=["检索"],
            retrieval_focus=["text"],
            expected_output_format="answer",
            entities=[],
        )


class Memory:
    def __init__(self):
        self.saved = []

    def load_for_prompt(self, **kwargs):
        from backend.workflows.research.contracts import LoadedMemoryContext

        return LoadedMemoryContext(memories=[], prompt_text="")

    def remember_answer(self, **kwargs):
        self.saved.append(kwargs)


@pytest.mark.parametrize("search", ["disabled", "empty", "error"])
@pytest.mark.parametrize("verify_error", [False, True])
def test_real_graph_returns_low_confidence_body_after_failed_search(search, verify_error):
    class Runtime:
        enabled = search != "disabled"
        calls = 0

        def collect(self, **kwargs):
            self.calls += 1
            if search == "error":
                raise RuntimeError("offline mock")
            return []

    class Retriever:
        def retrieve(self, **kwargs):
            return RetrievedContext()

    class Model:
        def invoke(self, messages):
            from langchain_core.messages import AIMessage

            return AIMessage(content="通用原理可以解释，具体试验条件需回查原文。")

    class Registry:
        def get(self, role):
            return Model()

    class Verifier:
        def verify(self, *, allow_refinement=True, **kwargs):
            assert allow_refinement is False
            if verify_error:
                raise RuntimeError("offline evaluator unavailable")
            # Even an overconfident keyword result must not certify an answer
            # generated without relevant evidence.
            return VerificationOutcome(
                trust_report=TrustReport(answer_supported=True, confidence=1, judge_mode="keyword"),
                revised_answer=AnswerDraft(
                    text="remove the answer", result={"answer": "remove the answer"}
                ),
            )

    memory, runtime = Memory(), Runtime()
    workflow = ResearchWorkflow(
        planner=Planner(),
        retriever=Retriever(),
        answerer=AnswerService(Registry()),
        verifier=Verifier(),
        memory=memory,
        mcp_runtime=runtime,
        evidence_policy_settings=EvidencePolicySettings(mcp_enabled=True),
    )
    response = workflow.invoke(ResearchChatRequest(query="常见正极有哪些？", user_id="local-test"))
    assert "通用原理可以解释" in response.result["answer"]
    assert response.result["answer"].startswith("证据提示")
    assert response.evidence_policy["answer_mode"] == "ungrounded_warning"
    assert response.trust_report.confidence_level == "low"
    assert response.trust_report.confidence is None
    assert memory.saved == []
    assert runtime.calls == (0 if search == "disabled" else 2 if search == "error" else 1)
    assert to_chat_response(response).trust_report["confidence_level"] == "low"
    frame = to_sse_frame(DoneEvent(response=response))
    assert '"confidence_level": "low"' in frame


@pytest.mark.parametrize(
    ("report", "level"),
    [
        (TrustReport(answer_supported=False, confidence=1, judge_mode="llm_judge"), "low"),
        (TrustReport(answer_supported=True, confidence=1, judge_mode="keyword"), "medium"),
        (
            TrustReport(
                answer_supported=True,
                confidence=0.5,
                judge_mode="llm_judge",
                claim_verdicts=[
                    ClaimVerdict(claim="c", verdict="partially_supported", evidence_ids=[1])
                ],
            ),
            "medium",
        ),
        (
            TrustReport(
                answer_supported=True,
                confidence=0.9,
                judge_mode="llm_judge",
                claim_verdicts=[ClaimVerdict(claim="c", verdict="supported", evidence_ids=[1])],
            ),
            "high",
        ),
        (
            TrustReport(
                answer_supported=True,
                confidence=0.9,
                judge_mode="llm_judge",
                claim_verdicts=[ClaimVerdict(claim="c", verdict="not_supported", evidence_ids=[1])],
            ),
            "low",
        ),
        (TrustReport(answer_supported=True, confidence=1, judge_mode="unavailable"), "low"),
    ],
)
def test_confidence_levels_are_evidence_categories(report, level):
    assert report.confidence_level == level
    assert report.model_dump()["confidence_level"] == level
    assert TrustReport.model_validate(report.model_dump()).confidence_level == level


def test_container_uses_the_default_answer_policy(monkeypatch):
    monkeypatch.delenv("NO_EVIDENCE_POLICY", raising=False)
    monkeypatch.delenv("ALLOW_UNGROUNDED_ANSWER", raising=False)
    container = Container(settings=AppSettings(_env_file=None))
    settings = container.evidence_policy_settings
    assert not hasattr(settings, "allow_ungrounded_answer")
    assert not hasattr(settings, "no_evidence_policy")


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_chat_stream_and_tasks_use_same_confidence_workflow(level):
    import json

    from fastapi.testclient import TestClient
    from langchain_core.documents import Document
    from langchain_core.messages import AIMessage

    from backend.api.app import create_app
    from backend.api.deps import get_research_chat_service, get_tasks_service
    from backend.application.research_chat.service import ResearchChatService
    from backend.application.tasks.service import TasksService

    body = "正极材料包括层状氧化物。"

    class Retriever:
        def retrieve(self, **kwargs):
            return RetrievedContext(
                documents=[] if level == "low" else [Document(page_content=body)]
            )

    class Registry:
        def get(self, role):
            return self

        def invoke(self, messages):
            return AIMessage(content=body)

    class Verifier:
        def verify(self, *, allow_refinement=True, **kwargs):
            # A positive judgment without retrieved evidence must still be downgraded.
            return VerificationOutcome(
                trust_report=TrustReport(
                    answer_supported=True,
                    confidence=0.92,
                    judge_mode="keyword" if level == "medium" else "llm_judge",
                    claim_verdicts=[
                        ClaimVerdict(claim=body, verdict="supported", evidence_ids=[1])
                    ],
                )
            )

    workflow = ResearchWorkflow(
        planner=Planner(),
        retriever=Retriever(),
        answerer=AnswerService(Registry()),
        verifier=Verifier(),
        answer_retry_enabled=True,
    )
    chat = ResearchChatService(workflow)
    app = create_app()
    app.dependency_overrides[get_research_chat_service] = lambda: chat
    app.dependency_overrides[get_tasks_service] = lambda: TasksService(chat_service=chat)
    client = TestClient(app)
    results = []
    for url in ("/chat", "/chat/stream", "/tasks/run"):
        response = client.post(url, json={"query": "正极材料有哪些？"})
        assert response.status_code == 200
        if url == "/chat/stream":
            frame = next(
                chunk for chunk in response.text.split("\n\n") if chunk.startswith("event: done")
            )
            payload = json.loads(frame.split("data: ", 1)[1])
        else:
            payload = response.json()
        assert payload["trust_report"]["confidence_level"] == level
        assert body in payload["result"]["answer"]
        results.append(payload["result"]["answer"])
    assert len(set(results)) == 1


@pytest.mark.parametrize("mode", ["refuse", "pending_external", "invalid"])
def test_resuming_at_answer_never_blocks_generation_or_upgrades_stale_policy(monkeypatch, mode):
    from langchain_core.messages import AIMessage

    from backend.workflows.research.nodes.answer import make_answer_node
    from backend.workflows.research.nodes.verify import make_verify_node

    class Registry:
        def get(self, role):
            return self

        def invoke(self, messages):
            return AIMessage(content="建议回查原文的测试条件。")

    class Verifier:
        def verify(self, **kwargs):
            return VerificationOutcome(
                trust_report=TrustReport(answer_supported=True, confidence=1)
            )

    monkeypatch.setattr(
        "backend.workflows.research.nodes.answer.get_stream_writer", lambda: lambda _: None
    )
    state = {
        "query": "材料容量如何？",
        "plan_draft": Planner().plan(),
        "retrieved_context": RetrievedContext(),
        "evidence_policy": {"answer_mode": mode, "should_call_llm": False, "should_run_mcp": True},
    }
    state.update(make_answer_node(AnswerService(Registry()))(state))
    assert state["evidence_policy"]["answer_mode"] == "ungrounded_warning"
    assert state["evidence_policy"]["should_call_llm"]
    assert not state["evidence_policy"]["should_run_mcp"]
    assert "建议回查原文" in state["result"]["answer"]
    assert make_verify_node(Verifier())(state)["trust_report"]["confidence_level"] == "low"
