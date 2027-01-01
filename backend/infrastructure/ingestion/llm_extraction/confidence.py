"""Grade PDF claims separately from their proposed experimental conditions."""

from .grounding import value_in_text
from .schemas import CONDITION_FIELDS, MeasurementRecord, MeasurementReview

# Only uncertainty is eligible for search. An unrecognised review reason
# stays in the review queue until its meaning is known.
_SEARCHABLE = {
    "missing_quantity",
    "sample_not_located",
    "sample_count_mismatch",
    "sample_order_unresolved",
    "protocol_order_unresolved",
    "rate_order_unresolved",
    "comparison_sample_unresolved",
    "comparison_quantity_unresolved",
    "shared_unit_assignment_unresolved",
    "figure_label_requires_review",
    "sentence_quantity_unresolved",
    "repeated_value",
    "missing_ordered_protocol",
    "multiple_exposure_times",
    "capacity_direction_ambiguous",
    "cell_type_ambiguous",
    "unknown_full_cell_mass_basis",
}


def grade_pdf(record, proposed, audit, pages):
    """Keep numeric proposals for recall without promoting them to measured facts."""
    reasons = set(audit["review_reasons"])
    conflicts = set(audit["conflicting_evidence_fields"])
    conflicts.update(k for k in CONDITION_FIELDS if k + "_mismatch" in reasons)
    if conflicts.intersection({"voltage_low_V", "voltage_high_V"}):
        conflicts.update(
            k
            for k in ("voltage_low_V", "voltage_high_V")
            if getattr(proposed, k) is not None or getattr(record, k) is not None
        )
    sources = audit["condition_sources"]
    fields = {}
    for field in CONDITION_FIELDS:
        if field in conflicts:
            fields[field] = "conflict"
        elif field in sources and getattr(record, field) is not None:
            fields[field] = "verified"
        elif getattr(proposed, field) is not None:
            fields[field] = "unverified"

    risks = set(reasons)
    page = next((p for p in pages if p.index == record.evidence_page), None)
    if not page or not record.evidence_quote.strip() or not record.material_mention.strip():
        risks.add("missing_source_or_sample")
    if audit["conflict"] or conflicts:
        risks.add("condition_conflict")
    if record.plausibility:
        risks.add(record.plausibility)
    if record.property == "diffusion_coefficient" and "missing_quantity" in reasons:
        # A range, order of magnitude or unrecognised exponent is not a scalar.
        risks.add("unresolved_diffusion_quantity")
    if record.grounding_status == "fail" and not (
        audit.get("visual_review", {}).get("matches")
        or (page and value_in_text(record.value, page.text))
    ):
        risks.add("no_page_trace")
    if risks - _SEARCHABLE:
        level = "low"
    elif (
        record.grounding_status == "pass"
        and record.chunk_id
        and audit["evidence_score"]
        and audit["sample_binding"] != "unresolved"
        and not risks
    ):
        level = "high"
    else:
        level = "medium"
    if audit["sample_binding"] == "unresolved":
        risks.add("sample_unresolved")
    if not audit["evidence_score"]:
        risks.add("quantity_or_assignment_unverified")
    review = MeasurementReview(
        level=level,
        proposed=proposed,
        fields=fields,
        risks=sorted(risks),
        sample_binding=audit["sample_binding"],
    )
    audit.update(
        confidence_level=level,
        condition_status=fields,
        risk_flags=review.risks,
        quantity_grounding=record.grounding_status,
    )
    updates = {"review": review}
    if level != "high" and record.grounding_status == "pass":
        updates["grounding_status"] = "partial"
    # Contradictory supplemental evidence overrides a local condition match.
    if conflicts:
        for field in conflicts:
            updates[field] = None
            sources.pop(field, None)
        updates["condition_evidence"] = [
            proof.model_copy(update={"fields": retained})
            for proof in record.condition_evidence
            if (retained := [k for k in proof.fields if k not in conflicts])
        ]
    return MeasurementRecord.model_validate(record.model_dump() | updates)
