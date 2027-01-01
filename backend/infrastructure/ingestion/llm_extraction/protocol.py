"""Recover explicitly stated conditions from the exact source sentence."""

from __future__ import annotations

import math
import re

from backend.domain.measurement_protocol import protocol_values, sample_state
from backend.infrastructure.graph.condition_backfill import _scope_error, voltage_windows
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord
from backend.infrastructure.ingestion.numeric_evidence import parse_numeric_evidence
from backend.infrastructure.ingestion.text_normalization import normalize_scientific_text

_BOUNDARY = re.compile(r"(?<=[.!?。；;])\s+|\n+")
_UNSAFE = re.compile(
    r"\b(?:annealed|calcined|heated|dried|sintered|synthesized|previously|reported by|"
    r"respectively|compared|control|either|other|from|approximately|about|nearly)\b"
    r"|[<>≤≥≈~]|\d\s*(?:,|and|or|[-–])\s*\d+(?:\.\d+)?\s*(?:C|°C|m?A/g|cycles?)\b",
    re.I,
)


def recover_protocol(record: MeasurementRecord, text: str) -> MeasurementRecord:
    """Expand only a unique contiguous text quote. Never inherit another sentence."""
    quote = record.evidence_quote.strip()
    if (
        record.grounding_status != "pass"
        or record.plausibility
        or record.modality != "text"
        or not record.chunk_id
        or not quote
        or text.count(quote) != 1
    ):
        return record
    sentence = next((s.strip() for s in _BOUNDARY.split(text) if quote in s), "")
    if not sentence or len(sentence) > 600 or sample_state(sentence) == "ambiguous":
        return record
    normalized = normalize_scientific_text(sentence, case_sensitive_units=True)
    if _UNSAFE.search(normalized) or _scope_error(
        record.model_dump(), {"paper_id": record.paper_id}, sentence
    ):
        return record
    # A second property (e.g. retention after 500 cycles next to initial
    # capacity) is a separate observation, even for the very same sample.
    quantities = [
        q
        for q in parse_numeric_evidence(normalized)
        if q.unit in {"mAh/g", "Ah/g", "%", "Wh/kg", "mWh/g", "cm2/s", "m2/s"}
        or (q.unit == "V" and q.kind == "scalar")
    ]
    if len(quantities) != 1 or quantities[0].kind != "scalar":
        return record
    values = protocol_values(normalized)
    if "voltage_low_V" in values:
        windows = voltage_windows(sentence)
        if (
            len(windows) != 1
            or values["voltage_low_V"] != {windows[0]["low"]}
            or values["voltage_high_V"] != {windows[0]["high"]}
        ):
            return record
    if any(len(v) != 1 for v in values.values()):
        return record
    updates = {}
    for key, candidates in values.items():
        number = next(iter(candidates))
        if not math.isfinite(number):
            return record
        current = getattr(record, key)
        if current is not None and not math.isclose(current, number):
            return record
        if current is not None:
            continue
        if key == "temperature_C" and not -100 <= number <= 150:
            return record
        if key in ("c_rate", "current_density_mA_g") and number <= 0:
            return record
        updates[key] = int(number) if key == "cycle_number" else number
    if not updates:
        return record
    return record.model_copy(update={**updates, "evidence_quote": sentence})


def method_hints(record: MeasurementRecord, chunks: list[dict], missing: set[str]) -> list[dict]:
    """Return co-occurrences for review only. Never pool them into a protocol."""
    if not record.material_mention.strip() or not missing:
        return []
    sample = re.compile(
        r"(?<![\w@./+-])" + re.escape(record.material_mention.strip()) + r"(?![\w@/′'+-]|\.\d)"
    )
    hints = []
    for meta in chunks:
        if meta["paper_id"] != record.paper_id or meta.get("modality", "text") != "text":
            continue
        if set(meta.get("review_flags", [])) - {"lexical_ligature_repaired"}:
            continue
        for sentence in _BOUNDARY.split(meta["normalized_text"]):
            if not sample.search(sentence) or _UNSAFE.search(sentence) or len(sentence) > 650:
                continue
            if not re.search(
                r"cycl(?:ing|ed|es?)|charg|capacit|retention|rate performance|电化学|循环|放电",
                sentence,
                re.I,
            ):
                continue
            conditions = protocol_values(sentence)
            found = {
                k: sorted(v)
                for k, v in conditions.items()
                if k in missing
                and all(math.isfinite(x) for x in v)
                and (k != "temperature_C" or all(-100 <= x <= 150 for x in v))
            }
            if not found:
                continue
            hints.append(
                dict(
                    paper_id=record.paper_id,
                    page=meta["page"],
                    chunk_id=meta["chunk_id"],
                    sentence=sentence,
                    conditions=found,
                    numeric_use_allowed=False,
                )
            )
    return hints
