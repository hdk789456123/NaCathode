from __future__ import annotations

import inspect
import logging
from dataclasses import replace
from typing import Any, cast

from backend.domain.trust import TrustReport
from backend.infrastructure.diagnostics import report_degradation
from backend.infrastructure.research.verification import (
    _local_verification_documents,
    _mcp_observations_to_documents,
)
from backend.workflows.research.contracts import (
    ResearchPlanDraft,
    VerificationOutcome,
    VerifierPort,
    append_trace,
)
from backend.workflows.research.nodes.answer_retry import classify_retry_failure, retry_skip_reason
from backend.workflows.research.policies.evidence import AnswerMode, EvidencePolicyDecision
from backend.workflows.research.state import ResearchGraphState, research_question

logger = logging.getLogger(__name__)


def _accepts_mcp_observations(verifier: VerifierPort) -> bool:
    try:
        parameters = inspect.signature(verifier.verify).parameters
    except (TypeError, ValueError):
        return True
    return "mcp_observations" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def supports_assessment_only(verifier: VerifierPort) -> bool:
    """Require an explicit contract; **kwargs alone cannot disable internal rewriting."""
    try:
        return "allow_refinement" in inspect.signature(verifier.verify).parameters
    except (TypeError, ValueError):
        return False


def make_verify_node(
    verifier: VerifierPort, *, allow_refinement: bool = True, track_attempts: bool = False, phase: str = "initial",
):
    def verify(state: ResearchGraphState) -> dict[str, object]:
        answer_draft = state.get("answer_draft")
        retrieved_context = state.get("retrieved_context")
        plan = cast(ResearchPlanDraft | None, state.get("plan_draft"))
        if answer_draft is None or retrieved_context is None:
            raise ValueError("Answer must run before verify.")
        if plan is None:
            raise ValueError("Planner must run before verify.")
        verify_kwargs: dict[str, Any] = {
            "query": research_question(state),
            "answer": answer_draft,
            "retrieved": retrieved_context,
            "plan": plan,
            "mode": state.get("mode"),
        }
        if _accepts_mcp_observations(verifier):
            verify_kwargs["mcp_observations"] = list(state.get("mcp_observations") or [])
        assessment_supported = supports_assessment_only(verifier)
        policy = EvidencePolicyDecision.for_generation(state.get("evidence_policy"))
        warning_only = policy.answer_mode is AnswerMode.UNGROUNDED_WARNING
        if (warning_only or not allow_refinement) and assessment_supported:
            verify_kwargs["allow_refinement"] = False
        error_type = None
        try:
            outcome = cast(Any, verifier.verify)(**verify_kwargs)
        except Exception as error:  # noqa: BLE001 - retain an explicit failed assessment for bounded retries
            report_degradation("verification", "assessment_failed", error)
            error_type = type(error).__name__
            logger.warning("Answer verification failed (%s)", error_type)
            outcome = VerificationOutcome(trust_report=TrustReport(
                answer_supported=False, judge_mode="unavailable", confidence=None,
                recommendation="验证服务暂不可用，当前回答尚未核实。",
            ))
        if warning_only and not error_type:
            # A background explanation is not a verified result, even if its
            # vocabulary overlaps strongly with a nearby paper.
            report = outcome.trust_report or TrustReport()
            outcome = VerificationOutcome(
                trust_report=report.model_copy(update={
                    "answer_supported": False,
                    "confidence": None,
                    "judge_mode": "insufficient_evidence",
                    "recommendation": "证据不足，当前回答仅供参考。具体实验数值和条件需查阅原文。",
                }),
                llm_judge=outcome.llm_judge,
            )
        if outcome.trust_report is None:
            outcome = replace(outcome, trust_report=TrustReport(
                judge_mode="unavailable", recommendation="未取得核验结果，具体结论需回查原文。",
            ))
        next_answer = outcome.revised_answer or answer_draft
        next_retrieved = outcome.refined_retrieved or retrieved_context
        judge_mode = outcome.trust_report.judge_mode if outcome.trust_report else "none"
        confidence = outcome.trust_report.confidence if outcome.trust_report else None
        trace_detail = f"judge_mode={judge_mode}, confidence={confidence if confidence is not None else 'n/a'}"
        if track_attempts:
            trace_detail = f"phase={phase}, {trace_detail}"
        update: dict[str, Any] = {
            "answer_draft": next_answer,
            "retrieved_context": next_retrieved,
            "result": dict(next_answer.result),
            "trust_report": outcome.trust_report.model_dump(mode="python")
            if outcome.trust_report
            else None,
            "crag": outcome.crag.to_payload() if outcome.crag else None,
            "self_rag": [reflection.to_payload() for reflection in outcome.self_rag],
            "llm_judge": [verdict.model_dump(mode="python") for verdict in outcome.llm_judge],
            "traces": append_trace(
                state.get("traces"),
                name="verify",
                detail=trace_detail,
                status="failed" if error_type else "completed",
            ),
        }
        if warning_only:
            update["evidence_policy"] = policy.to_payload()
        if track_attempts:
            if error_type:
                classification = {
                    "retry": False, "failure_type": "evaluator_unavailable",
                    "reason": "verification failed; no rewrite will be based on an unavailable evaluator",
                }
            else:
                verification_documents = [
                    *_local_verification_documents(next_retrieved),
                    *_mcp_observations_to_documents(list(state.get("mcp_observations") or [])),
                ]
                classification = classify_retry_failure(
                    update["trust_report"], verification_documents, query=research_question(state),
                )
            snapshot = {
                "phase": phase, "answer_text": next_answer.text,
                "trust_report": update["trust_report"], "crag": update["crag"],
                "self_rag": update["self_rag"], "llm_judge": update["llm_judge"],
            }
            if error_type:
                snapshot["error_type"] = error_type
            update["verification_attempts"] = [*(state.get("verification_attempts") or []), snapshot]
            if phase == "initial":
                update["retry_failure"] = classification
                update["verification_attempts"][-1]["failure_classification"] = classification
                reason = retry_skip_reason({**state, **update}, assessment_supported=assessment_supported)
                update["answer_retry"] = {
                    "attempts": 0, "status": "pending" if reason is None else ("verification_failed" if error_type else "skipped"),
                    "reason": reason or (outcome.trust_report.recommendation if outcome.trust_report else ""),
                }
            else:
                supported = outcome.trust_report is not None and outcome.trust_report.answer_supported
                update["answer_retry"] = {
                    **(state.get("answer_retry") or {}),
                    "status": "supported" if supported else "unsupported",
                    "reason": outcome.trust_report.recommendation if outcome.trust_report else "retry produced no trust report",
                }
                if classification.get("failure_type") == "same_source_conflict" and classification.get("retry"):
                    update["retry_failure"] = classification
                update["verification_attempts"][-1]["failure_classification"] = classification
            if error_type:
                cast(dict[str, Any], update["answer_retry"]).update(
                    status="verification_failed", error_type=error_type,
                    reason="verification failed; the answer remains unverified",
                )
        return update

    return verify
