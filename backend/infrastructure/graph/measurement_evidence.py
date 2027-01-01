"""Project PDF source details from one source row into either graph retrieval path."""

import hashlib
import json
import math

from langchain_core.documents import Document
from pydantic import ValidationError

from backend.domain.measurement_protocol import sample_state
from backend.infrastructure.graph.kg_builder import PDF_MEASUREMENT_IDENTITY
from backend.infrastructure.graph.source_measurements import SOURCE_MEASUREMENT_IDENTITY
from backend.infrastructure.ingestion.llm_extraction.schemas import (
    CONDITION_FIELDS,
    MeasurementRecord,
)

PDF_IDENTITIES = {SOURCE_MEASUREMENT_IDENTITY, PDF_MEASUREMENT_IDENTITY}


def _recovery_fields(row: dict, original: MeasurementRecord) -> dict | None:
    """Only a bound G3 delta may fill a previously missing source condition."""
    raw = row.get("recovery_json")
    if raw is None:
        return {}
    try:
        delta = json.loads(raw)
    except (TypeError, ValueError):
        return None
    mid = row.get("id") or row.get("measurement_id")
    if not isinstance(mid, str) or not isinstance(delta, dict):
        return None
    if (delta.get("measurement_id") != "Measurement:" + mid.removeprefix("Measurement:")
            or delta.get("source_record_sha256") != row.get("source_record_sha256")
            or original.model_row is None):
        return None
    fields = delta.get("fields")
    if not isinstance(fields, dict) or not fields:
        return None
    for key, item in fields.items():
        if not isinstance(item, dict) or row.get(key) != item.get("value"):
            return None
        pages = item.get("pages")
        if not isinstance(pages, list) or not pages or any(type(p) is not int or p < 1 for p in pages):
            return None
        value = item.get("value")
        if key in CONDITION_FIELDS:
            if getattr(original, key) is not None or type(value) not in (int, float) or not math.isfinite(value):
                return None
        elif key == "temperature_label" and value in ("room_temperature", "ambient_temperature"):
            if row.get("temperature_C") is not None:
                return None
        elif key != "environment_label" or value != "ambient_conditions":
            return None
    return fields


def attach_pdf_evidence(document: Document, row: dict) -> Document:
    """Never borrow quotes from the evidence node's other measurements."""
    meta = document.metadata
    raw = row.get("source_record_json")
    if (
        row.get("measurement_identity") not in PDF_IDENTITIES
        or not isinstance(raw, str)
        or hashlib.sha256(raw.encode()).hexdigest() != row.get("source_record_sha256")
    ):
        return document
    try:
        original = MeasurementRecord.model_validate_json(raw)
    except ValidationError:
        return document
    direct = original.model_row is not None
    if direct:
        if row.get("model_row", original.model_row) != original.model_row or row.get("data_origin") != "pdf_model":
            return document
    elif original.grounding_status != "pass" or row.get("grounding_status") != "pass":
        return document
    recovered = _recovery_fields(row, original)
    if (
        recovered is None
        or original.plausibility
        or (not direct and not original.evidence_page)
        or row.get("material_mention") != original.material_mention
        or any(row.get(k) != getattr(original, k) for k in CONDITION_FIELDS if k not in recovered)
        or meta.get("page") not in (None, original.evidence_page)
        or any(
            meta.get(k) != getattr(original, k)
            for k in (
                "paper_id",
                "chunk_id",
                "material_mention",
                "property",
                "unit",
                "value",
                "evidence_quote",
            )
        )
    ):
        return document
    fields = ("cell_type", "capacity_direction", "mass_basis", "retention_basis")
    if any(row.get(k) not in (None, getattr(original, k)) for k in fields):
        return document
    if direct:
        if recovered:
            meta["condition_recovery"] = recovered
            for key, item in recovered.items():
                pages = ", ".join(map(str, item["pages"]))
                reported = item.get("reported") or item["value"]
                document.page_content += f"\n条件补充 {key}={reported}（PDF 第 {pages} 页）"
        meta.update(model_row=original.model_row, data_origin="pdf_model")
        if original.evidence_page:
            meta["page"] = original.evidence_page
        if original.cell_type != "unknown":
            meta["cell_type"] = original.cell_type
        return document
    if original.review:
        pending = [k for k, v in original.review.fields.items() if v == "unverified"]
        meta.update(confidence_level=original.review.level, unverified_conditions=pending)
        if pending:
            document.page_content += "\n以下条件未核实，不用于定量结论：" + ", ".join(pending)
    meta["page"] = original.evidence_page
    qualifiers = {
        k: getattr(original, k) for k in fields if getattr(original, k) not in (None, "unknown")
    }
    if state := sample_state(original.evidence_quote):
        qualifiers["sample_state"] = state
    if qualifiers:
        meta.update(qualifiers)
        document.page_content += "\n" + ", ".join(f"{k}={v}" for k, v in qualifiers.items())
    table = original.table_evidence
    if table and original.modality == "table" and table.row == original.evidence_quote:
        meta.update(table_id=table.table_id,table_header=table.header,table_column=table.column,
                    table_cell=table.cell, evidence_modality="table")
        document.page_content += f"\n{table.table_id} 第 {table.column} 列（{table.header}）{table.cell}"
    conditions = meta.get("conditions", {})
    verified = [
        p.model_dump()
        for p in original.condition_evidence
        if all(
            conditions.get(k) is not None and conditions[k] == getattr(original, k)
            for k in p.fields
        )
    ]
    if verified:
        meta["condition_evidence"] = verified
        for proof in verified:
            fields = ", ".join(proof["fields"])
            document.page_content += f"\nPDF 第 {proof['page']} 页（{fields}）{proof['quote']}"
    return document
