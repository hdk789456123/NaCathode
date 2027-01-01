from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from backend.infrastructure.retrieval.metadata_extraction import extract_metadata


def extract_records(documents: list[Document]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for document in documents:
        metadata = dict(document.metadata)
        if metadata.get("numeric_use_allowed") is False or metadata.get("measurement_eligible") is False:
            continue
        text = document.page_content
        if "metric_candidates" in metadata:
            if text not in metadata["metric_candidates"]:
                continue
            from backend.infrastructure.ingestion.structured_corpus import normalize
            from backend.infrastructure.retrieval.structured_search import condition_mentions

            normalized = normalize(text)
            extracted = extract_metadata(
                normalized.replace("mAh/g", "mAh g-1").replace("mAh·g", "mAh g")
            )
            conditions = {kind: value for kind, value, *_ in condition_mentions(text)}
            extracted.update(
                max_c_rate=float(conditions["rate"]) if "rate" in conditions else None,
                temperature_c=float(conditions["temp"]) if "temp" in conditions else None,
                paper_id=metadata.get("paper_id"),
                chunk_id=metadata.get("chunk_id"),
                binding="single_sentence_candidate",
            )
        else:
            extracted = extract_metadata(text)
        row = {
            "modality": metadata.get("modality", "text"),
            "source": metadata.get("source_name"),
            "section": metadata.get("section_label") or metadata.get("section"),
            "evidence": document.page_content[:500],
        }
        row.update({key: value for key, value in extracted.items() if value is not None})
        if any(
            (
                row.get("max_capacity_mAh_g") is not None,
                row.get("best_retention_pct") is not None,
                row.get("max_cycle_count") is not None,
                bool(row.get("formulas")),
            )
        ):
            rows.append(row)
    return rows


def extract_metrics_tool(documents: list[Document]) -> list[dict[str, Any]]:
    return extract_records(documents)
