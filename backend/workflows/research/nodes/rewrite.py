"""Corrective retrieval: rewrite the query when local evidence is insufficient (plan v2, R4).

Inspired by CRAG (Yan et al., 2024): instead of re-running the *same* query (the old
behaviour, which returns the same documents), the query is reformulated and retrieval is
repeated, at most ``max_attempts`` times, before the MCP fallback / confidence-warning path.
"""

from __future__ import annotations

from typing import Any, Protocol

from backend.domain.query_intent import needs_numeric_evidence, numeric_search_terms
from backend.infrastructure.diagnostics import report_degradation
from backend.workflows.research.contracts import append_trace
from backend.workflows.research.state import ResearchGraphState, research_question


class QueryRewriterPort(Protocol):
    def rewrite(self, *, query: str, previous_queries: list[str]) -> str: ...


def needs_rewrite(state: ResearchGraphState, *, max_attempts: int) -> bool:
    policy: dict[str, Any] = dict(state.get("evidence_policy") or {})
    attempts = len(state.get("rewritten_queries") or [])
    return policy.get("local_evidence_status") == "insufficient" and attempts < max_attempts


def make_rewrite_node(rewriter: QueryRewriterPort):
    def rewrite(state: ResearchGraphState) -> dict[str, object]:
        original = research_question(state)
        previous = list(state.get("rewritten_queries") or [])
        tried = {original, *previous}
        if needs_numeric_evidence(original):
            # Preserve every bound, unit and material from the original question.
            candidates = [f"{original} {term}" for term in numeric_search_terms(original)]
            rewritten = next((q for q in candidates if q not in tried), "")
        else:
            rewritten = rewriter.rewrite(query=original, previous_queries=[original, *previous]).strip()
            if not rewritten or rewritten in tried:
                report_degradation("query_rewriter", "ineffective_rewrite")
                rewritten = ""
        if not rewritten:
            suffixes = ("sodium-ion cathode", "electrochemical performance", "cycling performance")
            rewritten = next(f"{original} {term}" for term in suffixes if f"{original} {term}" not in tried)
        return {
            "retrieval_query": rewritten,
            "rewritten_queries": [*previous, rewritten],
            "traces": append_trace(
                state.get("traces"),
                name="rewrite_query",
                detail=f"attempt={len(previous) + 1}, query={rewritten[:120]}",
            ),
        }

    return rewrite


class LocalQueryRewriter:
    """No external calls. Numeric requests are handled by the shared node."""

    def rewrite(self, *, query: str, previous_queries: list[str]) -> str:
        suffix = "sodium-ion cathode" if len(previous_queries) == 1 else "electrochemical performance"
        return f"{query} {suffix}"


class LLMQueryRewriter:
    """Keyword-oriented reformulation with the FAST chat model (no invented numbers)."""

    PROMPT = (
        "Rewrite the question into one search query for a sodium-ion battery cathode literature "
        "index. Expand abbreviations, add synonyms and the English technical terms, translate "
        "Chinese to English, and do NOT add numbers or facts that are not in the question. "
        "Return a single line of at most 60 words, query text only; no reasoning, explanation "
        "or answer.\n\nQuestion: {query}\nAlready tried: {previous}"
    )

    def __init__(self, chat_model: Any) -> None:
        self._model = chat_model

    def rewrite(self, *, query: str, previous_queries: list[str]) -> str:
        try:
            from backend.infrastructure.ai.model_usage import invoke_observed

            response = invoke_observed(
                self._model,
                self.PROMPT.format(query=query, previous=" | ".join(previous_queries)),
                component="query_rewrite",
            )
        except Exception as error:  # noqa: BLE001 - rewriting is best-effort
            report_degradation("query_rewriter", "generation_failed", error)
            return ""
        content = getattr(response, "content", response)
        return (
            content.strip().splitlines()[0][:300]
            if isinstance(content, str) and content.strip()
            else ""
        )
