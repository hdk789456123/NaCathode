from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, computed_field

_UNRESOLVED = re.compile(
    r"(?<!不)(?:互相矛盾|相互矛盾|存在冲突)|无法消解|(?:无法|不能)(?:确定|给出)唯一"
    r"|(?<!no )\b(?:conflicting (?:measurements|values|records|evidence)|unresolved (?:discrepancy|conflict))\b",
    re.I,
)


def unresolved_evidence(text: str) -> bool:
    """A well-supported description of a dispute cannot establish a single fact."""
    return bool(_UNRESOLVED.search(text))


class ClaimVerdict(BaseModel):
    claim: str
    verdict: str
    evidence_ids: list[int] = Field(default_factory=list)
    reasoning: str = ""
    failure_type: str | None = None


class TrustReport(BaseModel):
    answer_supported: bool = False
    # A supported description of missing data is not a completed numerical lookup.
    numeric_result_missing: bool = False
    citation_issue: bool = False
    evidence_overlap: float = 0.0
    unique_sources: int = 0
    recommendation: str = ""
    confidence: float | None = None
    judge_mode: str | None = None
    claim_verdicts: list[ClaimVerdict] = Field(default_factory=list)

    @computed_field
    @property
    def confidence_level(self) -> Literal["high", "medium", "low"]:
        """Evidence-support category, never a probability of correctness.

        Keyword overlap alone is only indicative. High confidence additionally
        requires a supported answer and a claim-level LLM assessment.
        """
        if self.judge_mode in {"insufficient_evidence", "unavailable"}:
            return "low"
        if any(
            item.verdict in {"contradicted", "not_supported"}
            or item.failure_type in {"same_source_conflict", "topic_mismatch", "condition_mismatch"}
            for item in self.claim_verdicts
        ):
            return "low"
        score = self.confidence if self.confidence is not None else self.evidence_overlap
        if not self.answer_supported:
            return "low"
        if (
            not self.numeric_result_missing
            and not self.citation_issue
            and self.judge_mode == "llm_judge"
            and self.claim_verdicts
            and score >= 0.7
            and all(
                item.verdict == "supported" and item.evidence_ids for item in self.claim_verdicts
            )
        ):
            return "high"
        return "medium"
