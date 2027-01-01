"""Data contracts shared by the gold standard, the regex baseline and the LLM extractor.

Measurements are modelled as n-ary facts: the meaning of "150 mAh/g" depends on the
current density / C-rate, voltage window, cycle number and temperature it was measured
at, so those conditions live on the measurement itself (plan v2, ADR-4).
"""

from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_serializer,
    model_validator,
)

# Includes the 99-page long paper. Batch submission has a separate request limit.
MAX_PDF_PAGES = 100

PropertyName = Literal[
    "specific_capacity",
    "capacity_retention",
    "average_voltage",
    "initial_coulombic_efficiency",
    "energy_density",
    "diffusion_coefficient",
]

CANONICAL_UNITS: dict[str, str] = {
    "specific_capacity": "mAh/g",
    "capacity_retention": "%",
    "average_voltage": "V",
    "initial_coulombic_efficiency": "%",
    "energy_density": "Wh/kg",
    "diffusion_coefficient": "cm2/s",
}

FamilyName = Literal["layered_oxide", "polyanion", "pba", "other", "unknown"]
Modality = Literal["text", "table", "caption", "figure"]

CONDITION_FIELDS: tuple[str, ...] = (
    "current_density_mA_g",
    "c_rate",
    "voltage_low_V",
    "voltage_high_V",
    "cycle_number",
    "temperature_C",
)


class Conditions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    current_density_mA_g: float | None = None
    c_rate: float | None = None
    voltage_low_V: float | None = None
    voltage_high_V: float | None = None
    cycle_number: int | None = Field(default=None, ge=0)
    temperature_C: float | None = None
    raw: str | None = None

    @model_validator(mode="after")
    def ordered_window(self) -> Conditions:
        if (self.voltage_low_V is not None and self.voltage_high_V is not None
                and self.voltage_low_V >= self.voltage_high_V):
            raise ValueError("voltage window must be increasing")
        return self


class PDFEvidenceSpan(BaseModel):
    """A quoted scope from a specific physical page of the same paper."""

    model_config = ConfigDict(extra="forbid")
    page: int = Field(strict=True, ge=1, le=MAX_PDF_PAGES)
    quote: str = Field(min_length=1, max_length=1500)
    fields: list[str] = Field(min_length=1, max_length=6)

    @field_validator("fields")
    @classmethod
    def known_fields(cls, fields: list[str]) -> list[str]:
        # conditions.raw is descriptive text. Keep it in the PDF audit only.
        metadata = {"cell_type", "material_mention", "property", "value", "unit", "raw"}
        if len(set(fields)) != len(fields) or set(fields).difference(CONDITION_FIELDS, metadata):
            raise ValueError("unknown or repeated PDF evidence field")
        return fields


class ConditionEvidence(PDFEvidenceSpan):
    """Only numerical conditions can enter the evidence verification step."""

    @field_validator("fields")
    @classmethod
    def valid_fields(cls, fields: list[str]) -> list[str]:
        if not set(fields) <= set(CONDITION_FIELDS):
            raise ValueError("invalid condition evidence fields")
        return fields


class MeasurementItem(BaseModel):
    """One measured value as returned by the extractor for a single chunk."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    _quarantined_evidence: list[dict] = PrivateAttr(default_factory=list)
    material_mention: str = ""
    property: PropertyName
    value: float
    unit: str = Field(pattern=r"\S")
    value_raw: str = ""
    conditions: Conditions = Field(default_factory=Conditions)
    evidence_page: int | None = Field(default=None, strict=True, ge=1, le=MAX_PDF_PAGES, exclude_if=lambda x: x is None)
    cell_type: Literal["half", "full", "unknown"] = Field(default="unknown", exclude_if=lambda x: x == "unknown")
    condition_evidence: list[ConditionEvidence] = Field(default_factory=list, exclude_if=lambda x: not x)
    evidence_quote: str = ""
    modality: Modality = "text"


class MaterialItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mention: str
    formula: str | None = None
    family_hint: FamilyName = "unknown"
    structure_type: str | None = None
    dopants: list[str] = Field(default_factory=list)
    synthesis_method: str | None = None
    evidence_quote: str = ""


class ControlObservationItem(BaseModel):
    """An explicitly reported undoped control, never inferred from a missing dopant list."""

    model_config = ConfigDict(extra="forbid")

    mention: str
    formula: str | None = None
    control_type: Literal["explicit_undoped"]
    evidence_quote: str = ""


class ChunkExtraction(BaseModel):
    """Structured output contract for one LLM call over one routed chunk."""

    model_config = ConfigDict(extra="forbid")

    materials: list[MaterialItem] = Field(default_factory=list)
    measurements: list[MeasurementItem] = Field(default_factory=list)
    controls: list[ControlObservationItem] = Field(default_factory=list)


class MaterialObservationRecord(BaseModel):
    """Paper-scoped material/dopant candidate with source location kept separate from claim validation."""

    model_config = ConfigDict(extra="forbid")

    observation_id: str
    paper_id: str
    sample_key: str
    mention: str
    formula: str | None = None
    family: FamilyName = "unknown"
    structure_type: str | None = None
    proposed_dopants: list[str] = Field(default_factory=list)
    synthesis_method: str | None = None
    evidence_quote: str = ""
    source_match_status: Literal[
        "unique_exact", "ambiguous_exact", "not_found", "empty_quote", "unavailable_legacy"
    ]
    source_chunk_id: str | None = None
    source_modality: Modality | None = None
    candidate_chunk_ids: list[str] = Field(default_factory=list)
    input_chunk_ids: list[str] = Field(default_factory=list)
    claim_status: Literal["candidate_only", "legacy_unverified"] = "candidate_only"
    dopant_support_status: Literal["not_assessed"] = "not_assessed"
    source: str = ""
    extraction_run_id: str = ""


class ControlObservationRecord(BaseModel):
    """Explicit-control candidate; source location does not certify the control claim."""

    model_config = ConfigDict(extra="forbid")

    observation_id: str
    paper_id: str
    sample_key: str
    mention: str
    formula: str | None = None
    control_type: Literal["explicit_undoped"] = "explicit_undoped"
    evidence_quote: str = ""
    source_match_status: Literal[
        "unique_exact", "ambiguous_exact", "not_found", "empty_quote", "unavailable_legacy"
    ]
    source_chunk_id: str | None = None
    source_modality: Modality | None = None
    candidate_chunk_ids: list[str] = Field(default_factory=list)
    input_chunk_ids: list[str] = Field(default_factory=list)
    claim_status: Literal["candidate_only"] = "candidate_only"
    control_support_status: Literal["not_assessed"] = "not_assessed"
    source: str = ""
    extraction_run_id: str = ""


class TableEvidence(BaseModel):
    """Verbatim page fragments used to interpret one table cell."""

    model_config = ConfigDict(extra="forbid")
    table_id: str
    header: str
    row: str
    column: int = Field(ge=2)
    cell: str


class MeasurementReview(BaseModel):
    """A qualitative grade for a value/sample pair, never a probability."""

    model_config = ConfigDict(extra="forbid")
    level: Literal["high", "medium", "low"]
    proposed: Conditions
    fields: dict[str, Literal["verified", "unverified", "conflict"]]
    risks: list[str]
    sample_binding: str


class MeasurementRecord(BaseModel):
    """Flat, paper-level measurement record used for gold data, predictions and evaluation."""

    model_config = ConfigDict(extra="ignore")

    paper_id: str
    material_mention: str = ""
    formula: str | None = None
    property: PropertyName
    value: float
    unit: str = ""
    value_raw: str = ""
    current_density_mA_g: float | None = None
    c_rate: float | None = None
    voltage_low_V: float | None = None
    voltage_high_V: float | None = None
    cycle_number: int | None = None
    temperature_C: float | None = None
    modality: Modality = "text"
    evidence_quote: str = ""
    evidence_page: int | None = Field(default=None, strict=True, ge=1, le=MAX_PDF_PAGES, exclude_if=lambda x: x is None)
    cell_type: Literal["half", "full", "unknown"] = Field(default="unknown", exclude_if=lambda x: x == "unknown")
    condition_evidence: list[ConditionEvidence] = Field(default_factory=list, exclude_if=lambda x: not x)
    table_evidence: TableEvidence | None = Field(default=None, exclude_if=lambda x: x is None)
    mass_basis: Literal["cathode", "anode", "both_electrodes", "whole_cell"] | None = Field(
        default=None, exclude_if=lambda x: x is None
    )
    capacity_direction: Literal["charge", "discharge", "reversible", "ambiguous"] | None = Field(
        default=None, exclude_if=lambda x: x is None
    )
    retention_basis: Literal["cycling", "exposure", "rate", "rate_recovery"] | None = Field(
        default=None, exclude_if=lambda x: x is None
    )
    source: str = ""  # "gold" | "regex" | "llm:<model>:<prompt_version>"
    # Provenance written by the LLM extractor (empty for gold / regex records).
    grounding_status: str = ""  # historical review only
    model_row: int | None = Field(default=None, ge=1, exclude_if=lambda x: x is None)
    conditions_raw: str | None = Field(default=None, exclude_if=lambda x: x is None)
    reported_page: int | None = Field(default=None, exclude_if=lambda x: x is None)
    reported_evidence: list = Field(default_factory=list, exclude_if=lambda x: not x)
    review: MeasurementReview | None = Field(default=None, exclude_if=lambda x: x is None)
    grounding_similarity: float | None = None
    plausibility: str = ""  # "" (ok) | "implausible"
    chunk_id: str = ""
    extraction_run_id: str = ""

    @model_serializer(mode="wrap")
    def serialize_measurement(self, handler):
        row = handler(self)
        if self.model_row is not None:
            for field in ("grounding_status", "grounding_similarity", "plausibility"):
                row.pop(field, None)
        return row

    @model_validator(mode="after")
    def validate_review(self) -> MeasurementRecord:
        if self.model_row is not None and (
            not self.source.startswith("llm:")
            or not self.source.endswith(":extract_pdf_v3")
            or self.review or self.grounding_status or self.plausibility
            or self.grounding_similarity is not None
        ):
            raise ValueError("PDF source rows cannot carry legacy review fields")
        if self.review is None:
            return self
        review = self.review
        if (review.level == "high") != (self.grounding_status == "pass"):
            raise ValueError("only high-confidence PDF measurements can pass")
        if review.level == "high" and (
            self.plausibility or not self.evidence_page or not self.chunk_id
            or not self.evidence_quote.strip() or not self.material_mention.strip()
            or review.sample_binding in ("", "unresolved") or review.risks
        ):
            raise ValueError("high-confidence PDF measurement lacks reliable evidence")
        if set(review.fields).difference(CONDITION_FIELDS):
            raise ValueError("unknown condition in PDF review")
        if "conflict" in review.fields.values() and review.level != "low":
            raise ValueError("conflicting conditions require review")
        for key in CONDITION_FIELDS:
            state = review.fields.get(key)
            if (getattr(self, key) is not None) != (state == "verified"):
                raise ValueError("only verified conditions can populate measurement fields")
            if getattr(review.proposed, key) is not None and state is None:
                raise ValueError("missing condition review")
        return self

    @field_validator(
        "formula",
        "current_density_mA_g",
        "c_rate",
        "voltage_low_V",
        "voltage_high_V",
        "cycle_number",
        "temperature_C",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("cycle_number", mode="before")
    @classmethod
    def _cycle_to_int(cls, value: object) -> object:
        # Independent of validator ordering: handles blanks itself.
        if isinstance(value, str):
            return int(float(value)) if value.strip() else None
        if isinstance(value, float):
            return int(value)
        return value


class MaterialRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    paper_id: str
    mention: str
    formula: str | None = None
    family: FamilyName = "unknown"
    structure_type: str | None = None
    dopants: str = ""  # ";"-separated element symbols in CSV form
    synthesis_method: str | None = None
    evidence_quote: str = ""
    source: str = ""

    @field_validator("formula", "structure_type", "synthesis_method", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value
