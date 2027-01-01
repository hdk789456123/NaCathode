"""Historical PDF evidence experiment. Production import is covered in test_pdf_direct."""
import json

import pytest

from backend.infrastructure.ingestion.llm_extraction import dual_evidence, pdf_input
from backend.infrastructure.ingestion.llm_extraction.client import parse_extraction
from backend.infrastructure.ingestion.llm_extraction.config import ExtractionSettings
from backend.infrastructure.ingestion.llm_extraction.router import Chunk
from backend.infrastructure.ingestion.llm_extraction.runner import PaperInput, load_prompt

RESULT = "NX delivered a discharge capacity of 145 mAh/g at 0.2 C."
METHOD = "NX half-cells were cycled between 1.8 and 4.1 V at 24 °C."
FIELDS = ["temperature_C", "voltage_low_V", "voltage_high_V"]


def example(method=METHOD, **changes):
    item = dict(
        material_mention="NX",
        property="specific_capacity",
        value=145,
        unit="mAh/g",
        evidence_quote=RESULT,
        evidence_page=2,
        cell_type="half",
        conditions={
            "c_rate": 0.2,
            "temperature_C": 24,
            "voltage_low_V": 1.8,
            "voltage_high_V": 4.1,
        },
        condition_evidence=[dict(page=1, quote=method, fields=FIELDS)],
    )
    item.update(changes)
    return dict(materials=[], measurements=[item])


def run(payload, method=METHOD, result=RESULT):
    s = pdf_input.pdf_settings(ExtractionSettings(_env_file=None, model="qwen3.7-plus"))
    chunks = (Chunk("P", 1, "text", method, "page1"), Chunk("P", 2, "text", result, "page2"))
    paper = PaperInput(
        "P",
        "",
        structured_chunks=chunks,
        mineru_evidence=(Chunk("P", 2, "text", result, "mineru"),),
    )
    jobs = pdf_input.plan([paper], {"P": []}, s)
    (key,) = jobs
    assert jobs[key]["messages"][0]["content"] == load_prompt("extract_pdf_v3")
    from backend.infrastructure.ingestion.llm_extraction.confidence import grade_pdf
    from backend.infrastructure.ingestion.llm_extraction.grounding import ground_value
    from backend.infrastructure.ingestion.llm_extraction.normalize import plausibility
    from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord

    parsed = parse_extraction(json.dumps(payload), pdf_evidence=True)
    assert not parsed.invalid_items
    (item,) = parsed.extraction.measurements
    g = ground_value(item.value, item.evidence_quote,
                     [c for c in chunks if c.index == item.evidence_page],
                     property_name=item.property)
    record = MeasurementRecord(
        paper_id=paper.paper_id, source=f"llm:{s.model}:{s.prompt_version}",
        grounding_status=g.status, grounding_similarity=g.similarity,
        plausibility=plausibility(item.property, item.value, item.unit),
        chunk_id=g.chunk.chunk_id if g.chunk else "",
        **item.model_dump(exclude={"conditions"}),
        **item.conditions.model_dump(exclude={"raw"}),
    )
    record, audit = dual_evidence.verify(
        record, chunks, paper.mineru_evidence, sample_names={item.material_mention},
        pdf_v3=True, declared_modality=item.modality,
    )
    audit.update(quarantined_evidence=item._quarantined_evidence,
                 proposed_conditions=item.conditions.model_dump(exclude_none=True))
    return grade_pdf(record, item.conditions, audit, chunks), audit


def test_condition_binding_and_provenance():
    r, a = run(example())
    assert r.grounding_status == "pass" and r.temperature_C == 24 and r.c_rate == 0.2
    assert (r.voltage_low_V, r.voltage_high_V) == (1.8, 4.1)
    assert a["condition_sources"]["temperature_C"]["page"] == 1
    assert a["condition_sources"]["c_rate"]["page"] == 2
    assert r.source.endswith(":extract_pdf_v3") and r.evidence_page == 2
    assert r.condition_evidence[0].quote == METHOD
    assert r.cell_type == "half"


@pytest.mark.parametrize(
    "method",
    [
        "NY half-cells were cycled between 1.8 and 4.1 V at 24 °C.",
        "NX full cells were cycled between 1.8 and 4.1 V at 24 °C.",
        "NX half-cells were dried at 24 °C.",
        "NX half-cells were cycled at 24 °C and 32 °C.",
        "NX half-cells were cycled at 24 °C unless otherwise specified.",
        "NX half-cells were cycled at 24 °C in a previous study.",
    ],
)
def test_unsafe_condition_does_not_pollute_value(method):
    r, a = run(example(method), method)
    assert r.temperature_C is None and r.grounding_status == "pass"
    assert a["unverified_conditions"]["temperature_C"] == 24


@pytest.mark.parametrize(
    "page,quote", [(2, METHOD), (7, METHOD), (1, METHOD.replace("24", "25")), (1, "NX ... 24 °C.")]
)
def test_invalid_condition_sources(page, quote):
    r, a = run(example(condition_evidence=[dict(page=page, quote=quote, fields=FIELDS)]))
    assert r.temperature_C is None and r.voltage_low_V is None and r.c_rate == 0.2
    assert a["unverified_conditions"]


def test_wrong_measurement_page_cannot_be_rescued_by_another_page():
    r, a = run(example(evidence_page=1))
    assert r.grounding_status != "pass" and a["evidence_score"] == 0


def test_missing_page_reviewed():
    r, a = run(example(evidence_page=None))
    assert r.grounding_status != "pass" and "missing_evidence_page" in a["review_reasons"]


def test_invalid_proof_field_rejected():
    item = example(condition_evidence=[dict(page=1, quote=METHOD, fields=["unknown"])])
    assert parse_extraction(json.dumps(item)).invalid_items == 1


def test_scope_and_conflict():
    shared = "All half-cells were cycled between 1.8 and 4.1 V at 24 °C."
    r, _ = run(example(shared), shared)
    assert r.temperature_C == 24
    r, a = run(example(conditions=dict(temperature_C=36, c_rate=0.2)))
    assert r.temperature_C is None and "temperature_C" in a["unverified_conditions"]


def test_legacy_pdf_cannot_be_planned_for_production():
    s = ExtractionSettings(_env_file=None, prompt_version="extract_v2")
    with pytest.raises(ValueError, match="extract_pdf_v3"):
        pdf_input.plan([], {}, s)


def test_same_sentence_recovery_retains_verifiable_scope():
    s = "NX delivered a discharge capacity of 145 mAh/g at 0.2 C at 24 °C."
    r, a = run(
        example(evidence_quote=RESULT[:-1], conditions={"c_rate": 0.2}, condition_evidence=[]),
        result=s,
    )
    assert r.temperature_C == 24 and a["condition_sources"]["temperature_C"]["quote"] == s


def test_unlocated_measurement_does_not_verify_its_conditions():
    r, a = run(example(evidence_page=1))
    assert not a["condition_sources"] and r.c_rate is None


def test_test_method_must_agree_with_observation_rate():
    other = "NX half-cells were cycled at 1 C and 24 °C."
    r, a = run(example(other), other)
    assert r.temperature_C is None and r.c_rate == 0.2


def test_distinct_cells_not_deduplicated():
    from backend.infrastructure.ingestion.llm_extraction.runner import dedupe_measurements

    half, _ = run(example())
    full = half.model_copy(update={"cell_type": "full"})
    assert dedupe_measurements([half, full])[1] == 0


def test_keep_verified_rate_series():
    result = (
        "NX delivered discharge capacities of 145 and 130 mAh/g at 0.2 C and 1 C, respectively."
    )
    r, _ = run(
        example(evidence_quote=result, conditions={"c_rate": 0.2}, condition_evidence=[]),
        result=result,
    )
    assert r.grounding_status == "pass" and r.c_rate == 0.2


@pytest.mark.parametrize("fields", [["raw"], ["raw", "temperature_C"]])
def test_pdf_raw_description_never_proves_numeric_conditions(fields):
    span = dict(page=1, quote=METHOD, fields=fields)
    doc = example(condition_evidence=[span])
    doc["measurements"][0]["conditions"]["raw"] = "cycling conditions"
    assert parse_extraction(json.dumps(doc)).invalid_items == 1
    r, audit = run(doc)
    assert audit["quarantined_evidence"] == [span]
    assert r.voltage_low_V is None and r.voltage_high_V is None
    assert r.temperature_C == (24 if "temperature_C" in fields else None)
    assert [p.fields for p in r.condition_evidence] == (
        [["temperature_C"]] if "temperature_C" in fields else []
    )


def test_pdf_auxiliary_metadata_is_audited_not_used_as_proof():
    proofs = [
        dict(page=1, quote=METHOD, fields=["cell_type", *FIELDS]),
        dict(page=2, quote=RESULT, fields=["material_mention", "property", "value", "unit"]),
    ]
    doc = example(condition_evidence=proofs)
    assert parse_extraction(json.dumps(doc)).invalid_items == 1
    r, a = run(doc)
    assert r.temperature_C == 24 and len(r.condition_evidence) == 1
    assert r.condition_evidence[0].fields == FIELDS
    assert a["quarantined_evidence"] == proofs
    assert a["proposed_conditions"] == doc["measurements"][0]["conditions"]
    assert "quarantined_evidence" not in r.model_dump()


@pytest.mark.parametrize(
    "changes",
    [
        {"fields": ["cell_type", "made_up"]},
        {"fields": ["cell_type", "cell_type"]},
        {"page": 0},
        {"quote": ""},
        {"unexpected": True},
    ],
)
def test_pdf_recovery_rejects_malformed_proofs(changes):
    proof = dict(page=1, quote=METHOD, fields=["cell_type"])
    proof.update(changes)
    doc = example(condition_evidence=[proof])
    assert parse_extraction(json.dumps(doc), pdf_evidence=True).invalid_items == 1


@pytest.mark.parametrize(
    "method",
    [
        "All electrochemical evaluations on half-cells were carried out at 24 °C.",
        "Galvanostatic tests of the assembled cells were performed at 24 °C.",
        "Electrochemical cycling was performed at 24 °C at a rate of 0.2 C.",
    ],
)
def test_unambiguous_test_method(method):
    r, a = run(example(method), method)
    assert r.temperature_C == 24 and a["condition_sources"]["temperature_C"]["page"] == 1


@pytest.mark.parametrize(
    "method",
    [
        "All electrochemical evaluations on full-cells were carried out at 24 °C.",
        "Electrochemical cycling was performed at room temperature.",
        "Electrochemical cycling was performed at 24 °C except for NX.",
        "Electrochemical cycling was performed at 24 °C for NY only.",
        "Electrochemical cycling was performed at 24 °C for impedance measurements.",
        "Electrochemical cycling was performed at 24 °C for CV tests.",
        "Electrochemical cycling was performed at 24 °C for the control sample.",
    ],
)
def test_method_exceptions(method):
    r, _ = run(example(method), method)
    assert r.temperature_C is None


def test_generic_method_in_mixed_cell_paper_is_ambiguous():
    method = "Electrochemical cycling was performed at 24 °C."
    r, _ = run(example(method), method + " Full cells were examined separately.")
    assert r.temperature_C is None


def test_conflicting_cross_page_methods_block_temperature():
    other = METHOD.replace("24", "26")
    proofs = [dict(page=1, quote=q, fields=FIELDS) for q in (METHOD, other)]
    r, a = run(example(condition_evidence=proofs), METHOD + " " + other)
    assert r.temperature_C is None and a["unverified_conditions"]["temperature_C"] == 24


def test_initial_capacity_and_retention_have_different_cycles():
    quote = "NX had an initial discharge capacity of 145 mAh/g and 95% capacity retention after 250 cycles."
    r, _ = run(
        example(
            property="capacity_retention",
            value=95,
            unit="%",
            evidence_quote=quote,
            conditions={"cycle_number": 250},
            condition_evidence=[],
        ),
        result=quote,
    )
    assert r.cycle_number == 250
    r, _ = run(
        example(evidence_quote=quote, conditions={"cycle_number": 1}, condition_evidence=[]),
        result=quote,
    )
    assert r.cycle_number == 1


def test_bibliography_does_not_define_test_cell_type_or_supply_proof():
    method = "Electrochemical cycling was performed at 24 °C."
    r, _ = run(example(method), method + " REFERENCES [1] Other authors. Full cells.")
    assert r.temperature_C == 24
    r, _ = run(example(method), "References (1) Title. " + method)
    assert r.temperature_C is None
    r, _ = run(example(method), method + " References to control samples. Full cells were tested.")
    assert r.temperature_C is None


def test_later_retention_count_is_not_the_initial_capacity_cycle():
    quote = "NX had an initial discharge capacity of 145 mAh/g and 95% capacity retention after 250 cycles."
    r, a = run(
        example(evidence_quote=quote, conditions={"cycle_number": 250}, condition_evidence=[]),
        result=quote,
    )
    assert r.cycle_number is None
    assert "cycle_number_mismatch" in a["review_reasons"]


def test_pdf_grade_keeps_unverified_conditions_separate():
    r, a = run(example(condition_evidence=[]))
    assert r.review.level == "high" and r.grounding_status == "pass"
    assert r.review.proposed.temperature_C == 24 and r.temperature_C is None
    assert r.review.fields["temperature_C"] == "unverified"
    assert r.review.fields["c_rate"] == "verified"
    assert a["confidence_level"] == "high"
    assert a["condition_status"] == r.review.fields


def test_unresolved_sample_is_only_a_search_hint():
    text = "It delivered a discharge capacity of 145 mAh/g at 0.2 C."
    r, a = run(example(evidence_quote=text, condition_evidence=[]), result=text)
    assert a["sample_binding"] == "unresolved"
    assert r.review.level == "medium" and r.grounding_status == "partial"
    assert "sample_unresolved" in r.review.risks


def test_pdf_review_rejects_false_promotion_and_condition_leak():
    from pydantic import ValidationError

    from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord

    r, _ = run(example(evidence_page=9))
    assert r.review.level == "low"
    with pytest.raises(ValidationError):
        MeasurementRecord.model_validate(r.model_dump() | {"grounding_status": "pass"})
    r, _ = run(example(condition_evidence=[]))
    with pytest.raises(ValidationError):
        MeasurementRecord.model_validate(r.model_dump() | {"temperature_C": 24})


def test_conflicting_conditions_are_not_searchable():
    r, _ = run(example(conditions={"c_rate": 2}, condition_evidence=[]))
    assert r.review.level == "low"
    assert r.review.fields["c_rate"] == "conflict"
    assert r.review.proposed.c_rate == 2 and r.c_rate is None


def test_dedupe_keeps_distinct_proposals():
    from backend.infrastructure.ingestion.llm_extraction.runner import dedupe_measurements

    records = [
        run(example(conditions={"temperature_C": t, "raw": raw}, condition_evidence=[]))[0]
        for t, raw in [(24, "24 °C"), (32, "32 °C"), (24, "at 24 °C")]
    ]
    kept, removed = dedupe_measurements(records)
    assert removed == 1 and [r.review.proposed.temperature_C for r in kept] == [24, 32]
