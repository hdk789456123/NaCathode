from __future__ import annotations

from typing import cast

from backend.workflows.research.contracts import ResearchPlanDraft, RetrieverPort, append_trace
from backend.workflows.research.state import ResearchGraphState, research_question


def make_retrieve_node(retrieval_service: RetrieverPort):
    def retrieve(state: ResearchGraphState) -> dict[str, object]:
        plan = cast(ResearchPlanDraft | None, state.get("plan_draft"))
        if plan is None:
            raise ValueError("Planner must run before retrieve.")
        rewritten = state.get("retrieval_query")
        retrieved = retrieval_service.retrieve(
            query=rewritten or research_question(state),
            plan=plan,
            mode=state.get("mode"),
        )
        effective_mode = state.get("mode") or "default"
        detail = f"mode={effective_mode}, documents={len(retrieved.documents)}"
        if research_question(state) != state["query"]:
            detail += ", followup=true"
        tools = retrieved.retrieved_by_tool
        intent_count = len({key.split("_")[1] for key in tools if key.startswith("intent_")})
        if intent_count:
            detail += f", intent_queries={intent_count}"
        for branch in ("step_back", "hyde"):
            if branch in tools:
                detail += f", {branch}=true"
        if rewritten:
            detail += ", rewritten=true"
        return {
            "retrieved_context": retrieved,
            "traces": append_trace(
                state.get("traces"),
                name="retrieve",
                detail=detail,
            )
        }

    return retrieve
