"""Offline checks for literal PDF evidence, independent of the development papers."""

import pytest

from backend.infrastructure.ingestion.llm_extraction.dual_evidence import verify
from backend.infrastructure.ingestion.llm_extraction.grounding import ground_value
from backend.infrastructure.ingestion.llm_extraction.router import Chunk
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord


def check(quote, value, prop="specific_capacity", source=None):
    return (
        ground_value(
            value, quote, [Chunk("p", 1, "text", source or quote, "pdf")], property_name=prop
        ).status
        == "pass"
    )


@pytest.mark.parametrize(
    ("quote", "source", "prop", "value"),
    [
        (
            "The specific capacity was 112 mAh/g.",
            "The speci\ue103c capacity was 112 mAh⋅g⁻¹ .",
            "specific_capacity",
            112,
        ),
        ("X (2.7 x 10-12 cm2 s-1)", "X (2.7 × 10− 12 cm² s⁻¹ )", "diffusion_coefficient", 2.7e-12),
        ("D was 1.4e-11 cm2/s", "D was 1.4 × 10⁻¹¹ cm²/s", "diffusion_coefficient", 1.4e-11),
        ("capacity retention of 80%", "capacity re\ufffetention of 80 %", "capacity_retention", 80),
    ],
)
def test_equivalent_print_forms(quote, source, prop, value):
    assert check(quote, value, prop, source)


@pytest.mark.parametrize("value", [121, 110, 90])
def test_shared_capacity(value):
    assert check("Discharge capacities of 121, 110, and 90 mAh g-1", value)
    assert check("A, B and C exhibited capacities of 121, 110 and 90 mAh/g", value)


@pytest.mark.parametrize(
    "source",
    [
        "after 121, 110 and 90 mAh/g",
        "capacities of approximately 121 and 90 mAh/g",
        "capacities between 121 and 130 mAh/g",
        "capacities of 121 to 130 mAh/g",
        "capacities of 121,500 mAh/g",
        "capacities of 121, 90 and 80 mA/g",
        "capacities of 121, 90 and 80 mAh/g ± 5",
        "capacities of 121 and 90 mAh/g/s",
        "capacities of 121 and 90 mAh/g to 140 mAh/g",
    ],
)
def test_no_unsupported_list(source):
    assert not check(source, 121)


def test_bad_exponent_and_damaged_minus_are_not_reconstructed():
    assert not check(
        "D was 1.4e-11 cm2/s", 1.4e-11, "diffusion_coefficient", "D was 1.4 × 10\x0111 cm2/s"
    )
    assert not check("D between 10-9.5 and 10-10 cm2/s", 1e-9, "diffusion_coefficient")
    assert not check("A discharged 121 mAh/g", 121, source="A discharged 121 mAh g\x011")
    assert not check("capacity of 121 mAh/g", 121, source="capacity of 121 MAh/g")
    assert not check("capacity close to 121 mAh/g", 121)


def review(
    quote, material, value, prop="specific_capacity", *, names=("AX", "BX"), child=False, **fields
):
    page = Chunk("p", 1, "text", quote, "pdf")
    row = MeasurementRecord(
        paper_id="p",
        material_mention=material,
        value=value,
        property=prop,
        unit="%" if prop != "specific_capacity" else "mAh/g",
        evidence_quote=quote,
        chunk_id="pdf",
        grounding_status="pass",
        **fields,
    )
    result, audit = verify(
        row, [page], [Chunk("p", 1, "text", quote, "child")] if child else [], sample_names=names
    )
    assert result.evidence_quote == quote
    assert (result.grounding_status == "pass") == (audit["evidence_score"] > 0)
    return audit["review_reasons"]


def test_parallel_values_follow_explicit_sample_order_even_with_child():
    quote = "Capacities of 121 and 90 mAh/g were obtained for AX and BX, respectively."
    assert not review(quote, "AX", 121)
    assert not review(quote, "BX", 90)
    assert review(quote, "BX", 121, child=True)
    assert review(quote, "AX", 90)
    assert review("The two samples exhibited capacities of 121 and 90 mAh/g.", "AX", 121)
    assert review("AX and BX exhibited capacities of 121, 100 and 90 mAh/g.", "AX", 121)


def test_sample_and_rate_scope():
    assert review("AX-2 delivered 90 mAh/g.", "AX", 90, names=("AX", "AX-2"))
    assert review("AX delivered 90 mAh/g. After 40 cycles it faded.", "AX", 90, cycle_number=40)
    assert review("AX delivered 90 mAh/g after 10 cycles.", "AX", 90, cycle_number=40)
    assert review("AX delivered 90 mAh/g at 2C.", "AX", 90, c_rate=1)
    assert review(
        "AX delivered capacities of 120 and 90 mAh/g at 1C and 2C, respectively.",
        "AX",
        90,
        c_rate=1,
    )
    assert not review(
        "AX delivered capacities of 120 and 90 mAh/g at 1C and 2C, respectively.",
        "AX",
        90,
        c_rate=2,
    )
    assert review(
        "After 100 cycles, the capacity retention was 86%.",
        "AX (x = 2 wt%)",
        86,
        "capacity_retention",
    )


@pytest.mark.parametrize(
    "quote",
    [
        "AX maintains 82% energy retention after 100 cycles.",
        "AX retained 82% of its original energy.",
        "AX has a coulombic efficiency of 82%.",
        "AX 电池的能量保持率为 82%。",
    ],
)
def test_wrong_percent_metric(quote):
    assert review(quote, "AX", 82, "capacity_retention", child=True)


def test_identify_local_metric():
    quote = "AX showed energy retention of 78% and capacity retention of 82%."
    assert not review(quote, "AX", 82, "capacity_retention")
    assert review(quote, "AX", 78, "capacity_retention")
    assert review(quote, "AX", 82, "initial_coulombic_efficiency")
    assert not review(
        "AX has an initial Coulombic efficiency of 82%.", "AX", 82, "initial_coulombic_efficiency"
    )


def source_review(quote, text, sample, value, *, names=("AX", "BX"), child=False):
    c = Chunk("p", 1, "text", text, "child" if child else "pdf")
    row = MeasurementRecord(
        paper_id="p",
        material_mention=sample,
        value=value,
        property="capacity_retention",
        unit="%",
        evidence_quote=quote,
        chunk_id="" if child else "pdf",
        grounding_status="partial" if child else "pass",
    )
    return verify(row, [] if child else [c], [c] if child else [], sample_names=names)


@pytest.mark.parametrize("child", [True, False])
def test_truncated_duplicate_does_not_hide_energy_metric(child):
    quote = "which remained at 88% after 200 cycles"
    source = (
        "AX had initial specific energy of 299 Wh/kg, "
        + quote
        + ", demonstrating excellent energy retention."
    )
    row, audit = source_review(quote, source, "AX", 88, child=child)
    assert row.grounding_status != "pass" and "metric_mismatch" in audit["review_reasons"]


def test_prior_capacity_list_requires_numeric_corroboration_and_matching_order():
    quote = "After 100 cycles, retained capacities were 90 and 40 mAh/g, corresponding to capacity retentions of 90% and 50%, respectively."
    text = (
        "Initial capacities of 100 and 80 mAh/g were obtained for AX and BX, respectively. " + quote
    )
    assert source_review(quote, text, "BX", 50)[0].grounding_status == "pass"
    assert source_review(quote, text, "AX", 50)[0].grounding_status != "pass"
    assert (
        source_review(quote, text.replace("100 and 80", "100 and 70"), "BX", 50)[0].grounding_status
        != "pass"
    )
    assert source_review(quote, text + " " + quote, "BX", 50)[0].grounding_status != "pass"


def test_rate_pairs_and_parenthetical_comparator():
    quote = "AX delivered 120 mAh/g at 1C and 84 mAh/g at 5C."
    assert not review(quote, "AX", 84, c_rate=5)
    assert review(quote, "AX", 84, c_rate=1)
    quote = "AX and BX showed capacities of 110 and 120 mAh/g, lower than CX (130 mAh/g)."
    assert not review(quote, "CX", 130, names=("AX", "BX", "CX"))
    assert review(quote, "AX", 130, names=("AX", "BX", "CX"))


def test_coating_fraction_must_be_explicit_in_the_same_sentence():
    quote = "the capacity retention was 82%."
    for suffix, ok in [
        ("2 wt% coating, ", True),
        ("1 wt% coating, ", False),
        ("2 wt% coating. ", False),
    ]:
        row, _ = source_review(
            quote,
            "With x = " + suffix + quote,
            "AX (x = 2 wt%)",
            82,
            names=("AX (x = 2 wt%)", "AX (x = 1 wt%)"),
        )
        assert (row.grounding_status == "pass") is ok


def test_parameter_series_needs_unique_explicit_order():
    quote = "The three samples were 134, 120 and 95 mAh/g for the first discharge capacity, respectively."
    names = ("x = 0", "x = 0.1", "x = 0.2")

    def evaluate(prefix, name):
        c = Chunk("p", 1, "text", prefix + quote, "pdf")
        row = MeasurementRecord(
            paper_id="p",
            material_mention=name,
            value=120,
            property="specific_capacity",
            unit="mAh/g",
            evidence_quote=quote,
            chunk_id="pdf",
            grounding_status="pass",
        )
        return verify(row, [c], [], sample_names=names)[0].grounding_status

    assert check(quote, 120)
    assert evaluate("Curves of NaMnO2 (x = 0, 0.1, 0.2). ", names[1]) == "pass"
    assert evaluate("Curves of NaMnO2 (x = 0, 0.1, 0.2). ", names[2]) != "pass"
    assert evaluate("Curves of NaMnO2 (x = 0, 0.1). ", names[1]) != "pass"
    assert (
        evaluate("Curves of NaMnO2 (x = 0, 0.1, 0.2). Other results follow. ", names[1]) != "pass"
    )
    assert evaluate("Curves of NaMnO2 (x = 0, 0.1, 0.1). ", names[1]) != "pass"


def test_multiday_series_is_not_ordinary_cycling():
    quote = "AX air-exposed 7 days and 30 days exhibited capacity retentions of 90% and 65%."
    assert review(quote, "AX", 90, "capacity_retention")
    assert review(quote, "AX", 65, "capacity_retention")


def test_unknown_numeric_sign_is_not_discarded():
    assert not check("capacity of 121 mAh/g", 121, source="capacity of \u00ad121 mAh/g")


def test_rate_retention_is_not_cycle_retention():
    q = "When the current density reaches 10C, the capacity retention of AX is 80%."
    assert review(q, "AX", 80, "capacity_retention", cycle_number=100)
    assert not review(q, "AX", 80, "capacity_retention", c_rate=10)


def test_false_match_in_a_comparison_is_reviewed():
    q = "Compared with AX, BX had capacities of 120 and 100 mAh/g."
    assert review(q, "AX", 120)


def test_leading_sentence_does_not_shift_ordered_sample_offsets():
    quote = "Fig. 2. (b) shows AX and BX had capacities of 121 and 90 mAh/g, respectively."
    assert not review(quote, "BX", 90)
    assert review(quote, "BX", 121)
