"""Exact attribution and partial verification of PDF measurements."""

import pytest

from backend.infrastructure.ingestion.llm_extraction.dual_evidence import verify
from backend.infrastructure.ingestion.llm_extraction.grounding import ground_value
from backend.infrastructure.ingestion.llm_extraction.router import Chunk
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord


def check(quote, value, sample="AX", *, other="", retention=False, **conditions):
    pages = [Chunk("paper", 1, "text", quote, "p1"), Chunk("paper", 2, "text", other, "p2")]
    prop = "capacity_retention" if retention else "specific_capacity"
    hit = ground_value(value, quote, pages[:1], property_name=prop)
    record = MeasurementRecord(
        paper_id="paper",
        material_mention=sample,
        property=prop,
        value=value,
        unit="%" if retention else "mAh/g",
        evidence_quote=quote,
        evidence_page=1,
        chunk_id="p1",
        grounding_status=hit.status,
        cell_type="half",
        **conditions,
    )
    r, a = verify(record, pages, [], sample_names=("AX", "BX", "CX"), pdf_v3=True)
    assert r.evidence_quote == a["quote"] == quote
    return r, a


def test_another_sentences_current_is_not_a_contradiction_or_a_source():
    text = "BX was tested at 1 C. AX delivered 123 mAh/g after 25 cycles."
    for rate in (1, 5):
        r, a = check(text, 123, c_rate=rate, cycle_number=25)
        assert r.grounding_status == "pass" and r.cycle_number == 25
        assert r.c_rate is None and a["unverified_conditions"]["c_rate"] == rate
        assert a["measurement_sentence"] == "AX delivered 123 mAh/g after 25 cycles."


def test_explicit_local_conflict_remains_blocked():
    r, _ = check("BX was tested at 1 C. AX delivered 123 mAh/g at 2 C.", 123, c_rate=1)
    assert r.grounding_status != "pass"


def test_repeated_values_across_sentences_do_not_become_unique():
    r, _ = check("BX delivered 123 mAh/g. AX delivered 123 mAh/g.", 123)
    assert r.grounding_status != "pass"


def test_split_comparison_in_result_sentence():
    text = "The test was at 1 C. AX and BX showed capacity retentions of 88% and 82%, respectively, compared to 65% for CX."
    for value, name in [(88, "AX"), (82, "BX"), (65, "CX")]:
        r, _ = check(text, value, name, retention=True, c_rate=1)
        assert r.grounding_status == "pass" and r.c_rate is None
        assert (
            check(text, value, "BX" if name != "BX" else "AX", retention=True)[0].grounding_status
            != "pass"
        )


@pytest.mark.parametrize(
    "prefix",
    [
        "The initial capacities of AX, BX, and CX were",
        "The discharge capacities at 1 C for AX, BX, and CX are",
    ],
)
def test_named_capacity_list(prefix):
    text = prefix + " 142, 130, and 111 mAh/g, respectively."
    for name, value in zip(("AX", "BX", "CX"), (142, 130, 111), strict=True):
        r, a = check(text, value, name)
        assert r.grounding_status == "pass" and a["sample_binding"] == "ordered"
        assert check(text, value, "BX" if name != "BX" else "AX")[0].grounding_status != "pass"


@pytest.mark.parametrize(
    "text",
    [
        "The capacities of AX and BX were 110 and 100 mAh/g.",
        "The capacities of AX and BX were 110 and 100 mAh/g, respectively, in reverse order.",
        "The capacities of AX and AX were 110 and 100 mAh/g, respectively.",
        "The capacities of AX and BX were 110, 104, and 100 mAh/g, respectively.",
        "The capacities of AX and UNKNOWN were 110 and 100 mAh/g, respectively.",
        "The capacities of AX and BX were about 110 and 100 mAh/g, respectively.",
        "The capacities of AX and BX were -110 and 100 mAh/g, respectively.",
    ],
)
def test_bad_lists(text):
    for name, val in [("AX", 110), ("BX", 100)]:
        assert check(text, val, name)[0].grounding_status != "pass"


def test_figure_header_is_a_source_only_for_the_same_sample_and_test():
    header = "Fig. 8b illustrates the long-cycle performance of AX and BX at 350 mA/g."
    result = " AX maintains a capacity retention of 89% after 100 cycles."
    r, a = check(header + result, 89, retention=True, current_density_mA_g=350, cycle_number=100)
    assert r.grounding_status == "pass" and r.current_density_mA_g == 350
    assert r.condition_evidence[0].quote == header
    assert a["condition_sources"]["current_density_mA_g"]["page"] == 1
    for bad in [
        header.replace("AX", "CX"),
        header.replace("350", "250"),
        header.replace("350", "50 and 350"),
        header.replace("long-cycle", "CV"),
    ]:
        assert (
            check(bad + result, 89, retention=True, current_density_mA_g=350)[
                0
            ].current_density_mA_g
            is None
        )


def test_repeated_sample_with_matching_current_and_initial_capacity():
    text = "The initial discharge capacity reached 137 mAh/g at 20 mA/g."
    restatement = "At 20 mA/g, the initial discharge capacity of AX reaches 137 mAh/g."
    r, a = check(text, 137, other=restatement, current_density_mA_g=20, cycle_number=1)
    assert a["sample_binding"] == "corroborated" and a["sample_source"]["page"] == 2
    assert a["sample_source"]["quote"] == restatement
    for other in [
        restatement.replace("20", "50"),
        restatement.replace("137", "137.2"),
        restatement.replace("AX", "BX"),
        restatement + " " + restatement.replace("AX", "BX"),
        "References [1] " + restatement,
        restatement.replace("AX", "aged AX"),
        restatement.replace("discharge", "charge"),
        restatement.replace("AX", "AX full cell"),
    ]:
        assert (
            check(text, 137, other=other, current_density_mA_g=20, cycle_number=1)[1][
                "sample_binding"
            ]
            == "unresolved"
        )


@pytest.mark.parametrize("word", ["charging", "charge", "discharge"])
def test_later_rate_cannot_leak_into_initial_capacity(word):
    text = f"AX has an initial {word} capacity of 133 mAh/g with a capacity retention of 81% after 100 cycles at 5 C."
    r, a = check(text, 133, c_rate=5, cycle_number=1)
    if word == "discharge":
        assert r.grounding_status == "pass" and r.cycle_number == 1
    else:
        assert r.grounding_status == "partial" and r.cycle_number is None
        assert "charge_capacity_not_discharge" in a["review_reasons"]
    assert r.c_rate is None and a["unverified_conditions"]["c_rate"] == 5


def test_restatement_is_preserved_for_followup_citation():
    other = "At 20 mA/g, the initial discharge capacity of AX reaches 137 mAh/g."
    r, _ = check(
        "The initial discharge capacity reached 137 mAh/g at 20 mA/g.",
        137,
        other=other,
        current_density_mA_g=20,
        cycle_number=1,
    )
    assert r.condition_evidence[0].quote == other and r.condition_evidence[0].fields == [
        "current_density_mA_g"
    ]


TESTER = "OMEGA TX700 battery test system was used to test the cycling and rate performance between 1.8 and 4.1 V."
SECOND = "The electrochemical performance of the cathode was investigated using the OMEGA test system in the voltage range of 1.8-4.1 V."
RESULT = "AX delivered an initial discharge capacity of 126 mAh/g at 20 mA/g."


def paired(method=TESTER, second=SECOND):
    pages = [
        Chunk("paper", 1, "text", method, "p1"),
        Chunk("paper", 2, "text", RESULT, "p2"),
        Chunk("paper", 3, "text", second, "p3"),
    ]
    r = MeasurementRecord(
        paper_id="paper",
        material_mention="AX",
        property="specific_capacity",
        value=126,
        unit="mAh/g",
        current_density_mA_g=20,
        cycle_number=1,
        voltage_low_V=1.8,
        voltage_high_V=4.1,
        evidence_page=2,
        evidence_quote=RESULT,
        cell_type="half",
        chunk_id="p2",
        grounding_status="pass",
    )
    return verify(r, pages, [], sample_names=("AX", "BX"), pdf_v3=True)


def test_two_distinct_sections_identify_a_common_protocol():
    r, a = paired()
    assert r.voltage_high_V == 4.1
    assert {p.page for p in r.condition_evidence} == {1, 3}
    assert a["window_binding"] == "instrument_protocol"


@pytest.mark.parametrize(
    "second",
    [
        "",
        SECOND.replace("OMEGA", "DELTA"),
        SECOND.replace("4.1", "4.3"),
        SECOND.replace("cathode", "BX"),
        SECOND.replace("electrochemical performance", "CV performance"),
        SECOND + " AX was cycled between 2 and 4 V.",
        SECOND + " Also tested in a full cell.",
        SECOND.replace("V.", "V for the control only."),
        SECOND.replace("cathode", "aged cathode"),
        "References [1] " + SECOND,
        SECOND.replace("cathode", "cathode at 1 C"),
    ],
)
def test_instrument_name_alone_does_not_justify_a_window(second):
    assert paired(second=second)[0].voltage_high_V is None


def test_distinguish_charge_ordering_from_a_second_test_window():
    discussion = "A skewed curve in the high voltage range (3.9-4.1 V) suggests charge ordering."
    assert paired(second=SECOND + " " + discussion)[0].voltage_high_V == 4.1
    assert (
        paired(second=SECOND + " AX was charged in a voltage range of 2.2-4.1 V.")[0].voltage_high_V
        is None
    )


def test_a_different_rate_is_not_proof_of_the_initial_cycle():
    r, _ = check(
        "AX has an initial discharge capacity of 133 mAh/g at 1 C and retained 81% after 100 cycles at 5 C.",
        133,
        c_rate=1,
        cycle_number=1,
    )
    assert r.c_rate == 1 and r.cycle_number == 1
    assert (
        check(
            "AX has an initial discharge capacity of 133 mAh/g at 1 C and retained 81% after 100 cycles at 5 C.",
            133,
            c_rate=5,
            cycle_number=1,
        )[0].grounding_status
        != "pass"
    )
