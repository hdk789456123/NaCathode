"""Use the real request and verification path with synthetic answer and judge adapters."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from backend.api.app import create_app
from backend.api.deps import get_research_chat_service, get_tasks_service
from backend.application.research_chat.service import ResearchChatService
from backend.application.tasks.service import TasksService
from backend.domain.citation import Citation
from backend.infrastructure.ai.model_usage import capture_model_usage
from backend.infrastructure.research.answering import AnswerService
from backend.infrastructure.research.planning import PlanSchema
from backend.infrastructure.research.verification import RegistryJudgeAdapter, VerificationService
from backend.infrastructure.verification.runtime import VerificationRuntimeSettings
from backend.workflows.research.contracts import LoadedMemoryContext, RetrievedContext
from backend.workflows.research.graph import ResearchWorkflow


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream", "/tasks/run"])
@pytest.mark.parametrize("retry_enabled", [False, True])
@pytest.mark.parametrize("conflict", [True, False])
def test_judge_fields_and_final_citation_survive_serialization(endpoint, retry_enabled, conflict):
    body = "Sodium capacity improves."
    calls = []
    saved = []
    failure = "condition_mismatch" if conflict else None

    def retrieve(**kwargs):
        calls.append("retrieve")
        return RetrievedContext(
            documents=[
                Document(page_content="Independent evidence.", metadata={"source_name": "demo"})
            ],
            citations=[Citation(source_name="demo", page=7, chunk_id="demo-7")],
        )

    def refine(**kwargs):
        calls.append("refine")
        return RetrievedContext()

    def generate(messages):
        calls.append("generate")
        return AIMessage(content=body)

    def judge(messages):
        calls.append("judge")
        return AIMessage(
            content=json.dumps(
                dict(score=1, reason="fixture", evidence_ids=[1], failure_type=failure)
            )
        )

    settings = VerificationRuntimeSettings(
        self_rag_enabled=False,
        self_rag_max_reflections=0,
        crag_enabled=True,
        crag_confidence_high=0.9,
        crag_confidence_low=0.3,
        llm_judge_enabled=True,
    )
    registry = SimpleNamespace(
        is_configured=lambda role: True, get=lambda role, **kw: SimpleNamespace(invoke=judge)
    )
    workflow = ResearchWorkflow(
        planner=SimpleNamespace(plan=lambda **kw: PlanSchema()),
        retriever=SimpleNamespace(retrieve=retrieve),
        answerer=AnswerService(SimpleNamespace(get=lambda role: SimpleNamespace(invoke=generate))),
        verifier=VerificationService(
            settings,
            retriever=SimpleNamespace(retrieve=refine),
            judge=RegistryJudgeAdapter(registry),
        ),
        memory=SimpleNamespace(
            load_for_prompt=lambda **kw: LoadedMemoryContext(memories=[], prompt_text=""),
            remember_answer=lambda **kw: saved.append(kw),
        ),
        answer_retry_enabled=retry_enabled,
    )
    chat = ResearchChatService(workflow)
    app = create_app()
    app.dependency_overrides[get_research_chat_service] = lambda: chat
    app.dependency_overrides[get_tasks_service] = lambda: TasksService(chat_service=chat)
    with capture_model_usage() as ledger:
        response = TestClient(app).post(
            endpoint, json={"query": "What is reported?", "user_id": "local-fixture"}
        )
    assert response.status_code == 200
    assert [call["component"] for call in ledger.calls] == [
        "answer_generation",
        "independent_judge",
    ]
    if endpoint == "/chat/stream":
        done = [x for x in response.text.split("\n\n") if x.startswith("event: done")]
        assert len(done) == 1
        payload = json.loads(done[0].split("data: ", 1)[1])
    else:
        payload = response.json()
    assert calls == ["retrieve", "generate", *([] if retry_enabled else ["refine"]), "judge"]
    assert payload["result"]["answer"] == body
    assert [(c["chunk_id"], c["page"]) for c in payload["citations"]] == [("demo-7", 7)]
    trust = payload["trust_report"]
    assert trust["confidence_level"] == ("low" if conflict else "high")
    assert len(saved) == int(not conflict)
    assert trust["claim_verdicts"][0].get("failure_type") == failure
    assert payload["llm_judge"][0].get("failure_type") == failure
