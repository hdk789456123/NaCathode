"""Build a modelling table from grounded measurement records (plan v2, R3b / ADR-13)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from backend.domain.measurement_protocol import sample_state
from backend.infrastructure.ingestion.llm_extraction.schemas import (
    CANONICAL_UNITS,
    MaterialRecord,
    MeasurementRecord,
)
from backend.infrastructure.ml.features import featurize

ELEMENT_UNIVERSE_MIN_COUNT = 5


@dataclass
class ModelTable:
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series  # paper_id: the unit for GroupKFold
    weights: pd.Series  # per-row confidence from grounding; 1.0 when unknown
    meta: pd.DataFrame
    dropped: dict[str, int]


def confidence_weight(record: MeasurementRecord) -> float:
    """Trust in one extracted value, used as ``sample_weight`` during training.

    Fully grounded values weigh 1.0; a ``partial`` record (the quote exists but does not
    contain the number) is capped at 0.5 so it cannot dominate the fit, and the grounding
    similarity is used directly when present.
    """
    similarity = record.grounding_similarity
    if record.grounding_status == "partial":
        base = similarity if similarity is not None else 0.5
        return max(0.0, min(float(base), 0.5))
    if similarity is not None:
        return max(0.0, min(1.0, float(similarity)))
    return 1.0


def build_table(
    records: list[MeasurementRecord],
    materials: list[MaterialRecord],
    *,
    property_name: str,
    require_grounded: bool = True,
    max_cycle_for_retention: int | None = None,
) -> ModelTable:
    if max_cycle_for_retention is not None and (
        type(max_cycle_for_retention) is not int or max_cycle_for_retention < 0
    ):
        raise ValueError("max_cycle_for_retention must be a nonnegative integer")
    info: dict[tuple[str, str], MaterialRecord] = {(m.paper_id, " ".join(m.mention.split())): m for m in materials}
    dropped = {"wrong_property": 0, "ungrounded": 0, "implausible": 0, "no_formula": 0}
    rows: list[dict[str, float]] = []
    meta: list[dict[str, object]] = []
    targets: list[float] = []
    groups: list[str] = []
    weights: list[float] = []
    for source_record_position, record in enumerate(records):
        if record.property != property_name:
            dropped["wrong_property"] += 1
            continue
        explicit_gold = record.source == "gold" and not record.grounding_status
        if record.model_row is not None and record.unit != CANONICAL_UNITS[property_name]:
            dropped["different_unit"] = dropped.get("different_unit", 0) + 1
            continue
        if require_grounded and record.model_row is None and record.grounding_status != "pass" and not explicit_gold:
            dropped["ungrounded"] += 1
            continue
        if record.plausibility:
            dropped["implausible"] += 1
            continue
        if property_name == "capacity_retention" and max_cycle_for_retention is not None and (
            record.cycle_number is None or not 0 <= record.cycle_number <= max_cycle_for_retention
        ):
            dropped["outside_cycle_scope"] = dropped.get("outside_cycle_scope", 0) + 1
            continue
        material = info.get((record.paper_id, " ".join(record.material_mention.split())))
        features = featurize(
            record,
            structure_type=material.structure_type if material else None,
            dopants=[d for d in (material.dopants.split(";") if material else []) if d],
        )
        if features is None:
            dropped["no_formula"] += 1
            continue
        rows.append(features)
        targets.append(record.value)
        groups.append(record.paper_id)
        weights.append(confidence_weight(record))
        meta.append({"paper_id": record.paper_id, "grounding_status": record.grounding_status, "sample_state": sample_state(record.evidence_quote), "material": record.material_mention, "formula": record.formula,
                     "source_record_position": source_record_position, "chunk_id": record.chunk_id,
                     "extraction_run_id": record.extraction_run_id})
    frame = pd.DataFrame(rows).fillna({c: 0.0 for c in pd.DataFrame(rows).columns if c.startswith(("el_", "family_", "struct_"))})
    return ModelTable(
        frame,
        pd.Series(targets, name=property_name),
        pd.Series(groups, name="paper_id"),
        pd.Series(weights, name="weight"),
        pd.DataFrame(meta),
        dropped,
    )
