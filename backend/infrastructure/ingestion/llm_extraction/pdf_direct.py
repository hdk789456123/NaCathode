"""Map a complete PDF response to source rows without making evidence judgements."""

from __future__ import annotations

import json
from collections import defaultdict

from pydantic import BaseModel, ConfigDict, Field

from .client import _coerce_material, _coerce_measurement
from .schemas import (
    CONDITION_FIELDS,
    MaterialItem,
    MaterialRecord,
    MeasurementRecord,
    Modality,
    PropertyName,
)


class ReportedConditions(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    current_density_mA_g: float | None = None
    c_rate: float | None = None
    voltage_low_V: float | None = None
    voltage_high_V: float | None = None
    cycle_number: int | None = None
    temperature_C: float | None = None
    raw: str | None = None


class ReportedMeasurement(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    material_mention: str = ""
    property: PropertyName
    value: float
    unit: str = Field(pattern=r"\S")
    value_raw: str = ""
    conditions: ReportedConditions = Field(default_factory=ReportedConditions)
    evidence_page: int | None = None
    evidence_quote: str = ""
    condition_evidence: list = Field(default_factory=list)
    cell_type: str = "unknown"
    modality: Modality = "text"


def parse_pdf_output(content):
    obj = json.loads(content)
    if not isinstance(obj, dict) or not all(
        isinstance(obj.get(k), list) for k in ("materials", "measurements")
    ):
        raise ValueError("PDF response requires materials and measurements arrays")
    materials = [MaterialItem.model_validate(_coerce_material(m)) for m in obj["materials"]]
    measurements = []
    for row in obj["measurements"]:
        item = _coerce_measurement(row)
        proof = item.get("condition_evidence")
        if proof is not None and not isinstance(proof, list):
            item["condition_evidence"] = [proof]
        elif proof is None:
            item["condition_evidence"] = []
        if item.get("cell_type") not in ("half", "full"):
            item["cell_type"] = "unknown"
        measurements.append(ReportedMeasurement.model_validate(item))
    return materials, measurements


def pdf_result(paper, batch, content, source, run_id):
    from .runner import PaperResult

    items, values = parse_pdf_output(content)
    formulas = defaultdict(set)
    materials = []
    for m in items:
        if m.mention and m.formula:
            formulas[m.mention].add(m.formula)
        materials.append(
            MaterialRecord(
                paper_id=paper.paper_id,
                mention=m.mention,
                formula=m.formula,
                family=m.family_hint,
                structure_type=m.structure_type,
                dopants=";".join(m.dopants),
                synthesis_method=m.synthesis_method,
                evidence_quote=m.evidence_quote,
                source=source,
            )
        )
    pages = {p.index: p.chunk_id for p in batch.chunks}
    rows = []
    for number, item in enumerate(values, 1):
        names = formulas[item.material_mention]
        page = item.evidence_page
        # A reported page is a pointer, not proof that the quote was found there.
        rows.append(
            MeasurementRecord(
                paper_id=paper.paper_id,
                source=source,
                extraction_run_id=run_id,
                model_row=number,
                chunk_id=pages.get(page, ""),
                evidence_page=page if page in pages else None,
                reported_page=page,
                conditions_raw=item.conditions.raw,
                reported_evidence=item.condition_evidence,
                formula=next(iter(names)) if len(names) == 1 else None,
                **item.model_dump(exclude={"conditions", "evidence_page", "condition_evidence"}),
                **item.conditions.model_dump(include=set(CONDITION_FIELDS)),
            )
        )
    return PaperResult(paper.paper_id, rows, materials)
