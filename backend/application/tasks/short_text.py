"""One explicit, read-only call for an English paper excerpt. No PDF or graph writes."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.domain.measurement_prompt import messages
from backend.infrastructure.ingestion.llm_extraction.client import CompletionBackend

Property = Literal["specific_capacity", "capacity_retention"]


class ExcerptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    property: Property
    excerpt: str = Field(min_length=1, max_length=1100)


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    material_mention: str
    property: Property
    value: float
    unit: str
    c_rate: float | None
    cycle_number: float | None


class ExcerptResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    measurements: list[Reading]


async def extract_excerpt(request: ExcerptRequest, backend: CompletionBackend) -> ExcerptResult:
    content, usage = await backend.complete(messages(request.excerpt, request.property))
    if usage.get("finish_reason") != "stop":
        raise ValueError("Incomplete extraction")
    return ExcerptResult.model_validate_json(content)
