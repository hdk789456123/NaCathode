"""Local cross-checks only. Never include MinerU text in the visual request."""

from .grounding import exact_quote_chunk_ids, ground_value
from .measurement_checks import (
    assignment_checks,
    comparison_clause,
    measurement_sentence,
    retention_basis,
)
from .protocol import recover_protocol
from .schemas import CONDITION_FIELDS


def verify(
    record, pages, children, *, sample_names=(), pdf_v3=False, layout=None, declared_modality=None
):
    if any(c.paper_id != record.paper_id for c in (*pages, *children)):
        raise ValueError("cross-paper evidence")
    all_pages, all_children = pages, children
    if pdf_v3:
        pages = [p for p in pages if p.index == record.evidence_page]
        children = [c for c in children if c.index == record.evidence_page]
    original = record
    layout_detail = {}
    if (
        pdf_v3
        and len(pages) == 1
        and layout
        and record.grounding_status != "pass"
        and not record.plausibility
    ):
        from .pdf_layout import body_restatement, match_table, visual_review

        page = pages[0]
        kind = declared_modality or record.modality
        if kind == "table":
            proof = match_table(record, page, layout.read(page, "table"))
            if proof:
                layout_detail.update(
                    model_quote=record.evidence_quote, table_evidence=proof.model_dump()
                )
                record = record.model_copy(
                    update=dict(
                        table_evidence=proof,
                        modality="table",
                        evidence_quote=proof.row,
                        chunk_id=page.chunk_id,
                        grounding_status="pass",
                        grounding_similarity=1.0,
                    )
                )
        elif kind in ("figure", "caption"):
            visual = visual_review(record, page, layout.read(page, "figure"))
            layout_detail["visual_review"] = visual
            if visual["caption"] and visual["figure_id"] and visual["panel_label"]:
                body = body_restatement(record, page, sample_names)
                if (
                    body
                    and ground_value(
                        record.value, body, [page], property_name=record.property
                    ).status
                    == "pass"
                ):
                    layout_detail.update(model_quote=record.evidence_quote, body_restatement=body)
                    record = record.model_copy(
                        update=dict(
                            modality="text",
                            evidence_quote=body,
                            chunk_id=page.chunk_id,
                            grounding_status="pass",
                            grounding_similarity=1.0,
                        )
                    )
    quote = record.evidence_quote
    pdf = next((c for c in pages if c.chunk_id == record.chunk_id), None)
    pdf_ok = record.grounding_status == "pass" and pdf is not None
    exact = exact_quote_chunk_ids(quote, children)
    hits = [
        c
        for c in children
        if c.chunk_id in exact
        and ground_value(record.value, quote, [c], property_name=record.property).status == "pass"
    ]
    child = hits[0] if len(hits) == 1 else None
    # A MinerU paragraph may span pages. Keep the verified PDF page,
    # but do not count another page as corroboration or inherit its conditions.
    page_mismatch = bool(pdf_ok and child and pdf.index != child.index)
    conflict = False
    if child and not pdf_ok and not record.plausibility:
        record = record.model_copy(
            update=dict(
                chunk_id=child.chunk_id,
                grounding_status="pass",
                grounding_similarity=1.0,
                modality=child.modality,
            )
        )
    anchor = pdf if pdf_ok else child
    target, scope_issues = record, []
    binding_detail = {}
    if pdf_v3:
        sentence = measurement_sentence(record, sample_names)
        if sentence is not record:
            binding_detail["measurement_sentence"] = sentence.evidence_quote
        target, scope_issues = comparison_clause(sentence, sample_names)
        if target is not sentence:
            binding_detail["comparison_clause"] = target.evidence_quote
    reasons, sample_binding = assignment_checks(
        target,
        sample_names,
        anchor.text if anchor else "",
        pdf_v3=pdf_v3,
        binding_detail=binding_detail,
    )
    if "table_evidence" in layout_detail and pdf_ok:
        sample_binding = "table_row"
        reasons = [r for r in reasons if r != "missing_quantity"]
    reasons.extend(scope_issues)
    if pdf_v3:
        from .pdf_metrics import metric_scope

        qualifiers, issues = metric_scope(target, anchor.text if anchor else "")
        reasons.extend(issues)
        record = record.model_copy(update=qualifiers)

    if layout_detail.get("visual_review") and "body_restatement" not in layout_detail:
        reasons.append("figure_label_requires_review")
    if pdf_v3 and not pages:
        reasons.append(
            "missing_evidence_page" if not record.evidence_page else "invalid_evidence_page"
        )
    if reasons and record.grounding_status == "pass":
        record = record.model_copy(update={"grounding_status": "partial"})
    proposals = {}
    recovered_sources = {}
    for c in [
        pdf if pdf_ok and exact_quote_chunk_ids(quote, pages) == [pdf.chunk_id] else None,
        None if page_mismatch else child,
    ]:
        if (
            binding_detail
            or layout_detail
            or c is None
            or c.modality != "text"
            or record.material_mention not in c.text
        ):
            continue
        candidate = recover_protocol(record.model_copy(update={"chunk_id": c.chunk_id}), c.text)
        for k in CONDITION_FIELDS:
            if getattr(record, k) is None and getattr(candidate, k) is not None:
                proposals.setdefault(k, set()).add(getattr(candidate, k))
                recovered_sources[k] = dict(
                    page=c.index, quote=candidate.evidence_quote, chunk_id=c.chunk_id
                )
    conflict |= any(len(v) > 1 for v in proposals.values())
    updates = {} if conflict else {k: next(iter(v)) for k, v in proposals.items()}
    if conflict:
        updates["grounding_status"] = "partial"
    record = record.model_copy(update=updates)
    detail = {}
    if pdf_v3:
        from .pdf_conditions import check_conditions, corroborate_sample

        if record.grounding_status == "pass" and sample_binding == "unresolved" and not reasons:
            witness = corroborate_sample(record, all_pages, sample_names)
            if witness:
                sample_binding = "corroborated"
                binding_detail["sample_source"] = witness

        if "body_restatement" in layout_detail or "table_evidence" in layout_detail:
            # An independent primary source confirms the quantity only. Do not
            # transfer conditions from the model's original caption or row.
            detail = dict(
                condition_sources={},
                conflicting_evidence_fields=[],
                proposed_evidence=[p.model_dump() for p in record.condition_evidence],
                unverified_conditions={
                    k: getattr(record, k)
                    for k in CONDITION_FIELDS
                    if getattr(record, k) is not None
                },
            )
            record = record.model_copy(
                update={**dict.fromkeys(CONDITION_FIELDS), "condition_evidence": []}
            )
        else:
            record, detail = check_conditions(
                record,
                all_pages,
                all_children,
                sample_names,
                sample_binding,
                recovered_sources if not conflict else {},
                binding_detail=binding_detail,
            )
        detail.update(binding_detail)
        detail.update(layout_detail)
        detail["metric_scope"] = qualifiers
        detail.update(declared_page=record.evidence_page, cell_type=original.cell_type)
    # Ordinal evidence strength, not a calibrated probability of sample correctness.
    score = (
        0
        if conflict or reasons or record.plausibility
        else int(pdf_ok) + int(child is not None and not page_mismatch)
    )
    return record, dict(
        **detail,
        paper_id=record.paper_id,
        material=record.material_mention,
        property=record.property,
        value=record.value,
        quote=quote,
        pdf_status=original.grounding_status,
        pdf_page=pdf.index if pdf_ok else None,
        mineru_ids=[c.chunk_id for c in hits],
        mineru_page=child.index if child else None,
        page_mismatch=page_mismatch,
        conflict=conflict,
        recovered=[k for k in updates if k in CONDITION_FIELDS and getattr(record, k) is not None],
        evidence_score=score,
        review_reasons=reasons,
        sample_binding=sample_binding,
        retention_basis=record.retention_basis or retention_basis(record, quote),
    )
