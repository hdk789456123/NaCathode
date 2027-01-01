"""Synthetic multi-turn tests with LangGraph's actual in-memory checkpoint store."""

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver

from backend.application.research_chat.dto import ResearchChatRequest
from backend.domain.citation import Citation
from backend.domain.trust import TrustReport
from backend.infrastructure.research.planning import PlanSchema
from backend.workflows.research.contracts import AnswerDraft, RetrievedContext, VerificationOutcome
from backend.workflows.research.graph import ResearchWorkflow


def build(saver, seen, *, retry=False, pause=False):
    def plan(*, query, messages):
        seen.append([m.content for m in messages])
        return PlanSchema()

    def retrieve(*, query, **kwargs):
        return RetrievedContext(
            documents=[Document(page_content=query)],
            citations=[Citation(source_name="synthetic", page=1, chunk_id=query)],
        )

    def answer(*, query, messages, **kwargs):
        if pause:
            raise RuntimeError("simulated interruption")
        text = "reply-" + query
        return AnswerDraft(text=text, result={"answer": text})

    def verify(*, allow_refinement=True, **kwargs):
        return VerificationOutcome(
            trust_report=TrustReport(answer_supported=False, judge_mode="unavailable")
        )

    return ResearchWorkflow(
        planner=SimpleNamespace(plan=plan),
        retriever=SimpleNamespace(retrieve=retrieve),
        answerer=SimpleNamespace(answer=answer),
        verifier=SimpleNamespace(verify=verify),
        checkpointer=saver,
        answer_retry_enabled=retry,
    )


def request(query, user="dev", session="talk", history=()):
    return ResearchChatRequest(query=query, user_id=user, session_id=session, history=list(history))


def run(workflow, chat, stream):
    if stream:
        states = [state for mode, state in workflow.stream(chat) if mode == "values"]
        return workflow.answer_from_state(states[-1])
    return workflow.invoke(chat)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("session", ["", "   "])
def test_unscoped_requests_start_fresh(stream, session):
    seen, saver = [], InMemorySaver()
    workflow = build(saver, seen)
    for query in ("first", "second"):
        run(workflow, request(query, session=session), stream)
    assert seen == [["first"], ["second"]]
    assert not list(saver.list(None))


def test_conversation_identity_and_recovery_across_workflow_rebuilds():
    seen, saver = [], InMemorySaver()
    first = build(saver, seen)
    first.invoke(request("first"))
    second = build(saver, seen)
    run(second, request("new-topic", session="different"), True)
    run(second, request("own-topic", user="other"), False)
    result = run(second, request("followup"), True)
    assert seen == [["first"], ["new-topic"], ["own-topic"], ["first", "reply-first", "followup"]]
    assert [c.chunk_id for c in result.citations] == ["followup"]
    assert result.trust_report.confidence_level == "low"


@pytest.mark.parametrize("stream", [True, False])
def test_supplied_history_replaces_saved_snapshot_without_duplication(stream):
    seen, saver = [], InMemorySaver()
    workflow = build(saver, seen)
    workflow.invoke(request("first"))
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply-first"},
    ]
    run(workflow, request("next", history=history), stream)
    run(workflow, request("last", history=[{"role": "user", "content": "edited"}]), stream)
    run(workflow, request("another"), stream)
    assert seen[1:] == [
        ["first", "reply-first", "next"],
        ["edited", "last"],
        ["edited", "last", "reply-last", "another"],
    ]


def test_retry_diagnostics_are_not_restored_into_new_answer_when_disabled():
    seen, saver = [], InMemorySaver()
    previous = build(saver, seen, retry=True).invoke(request("first"))
    assert previous.result["verification_attempts"]
    result = build(saver, seen).invoke(request("next"))
    assert result.result == {"answer": "reply-next"}


def test_resume_at_interrupted_node_keeps_source_and_avoids_second_planning_pass():
    seen, saver = [], InMemorySaver()
    chat = request("interrupted")
    with pytest.raises(RuntimeError, match="simulated interruption"):
        build(saver, seen, pause=True).invoke(chat)
    workflow = build(saver, seen)
    config = workflow._invoke_config(chat)
    assert workflow._graph.get_state(config).next == ("answer",)
    result = workflow.answer_from_state(workflow._graph.invoke(None, config=config))
    assert result.result["answer"] == "reply-interrupted"
    assert [c.chunk_id for c in result.citations] == ["interrupted"]
    assert result.trust_report.confidence_level == "low"
    assert seen == [["interrupted"]]
