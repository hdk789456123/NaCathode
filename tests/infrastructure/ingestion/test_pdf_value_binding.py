"""Synthetic, paper-independent examples for PDF evidence binding."""

import pytest

from backend.infrastructure.ingestion.llm_extraction.dual_evidence import verify
from backend.infrastructure.ingestion.llm_extraction.grounding import ground_value
from backend.infrastructure.ingestion.llm_extraction.router import Chunk
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord


def bind(quote, value, material="AX", *, source=None, names=("AX", "BX", "CX"), **conditions):
    page = Chunk("paper", 1, "text", source or quote, "source")
    prop = "specific_capacity"
    hit = ground_value(value, quote, [page], property_name=prop)
    record = MeasurementRecord(
        paper_id="paper",
        material_mention=material,
        property=prop,
        value=value,
        unit="mAh/g",
        evidence_quote=quote,
        evidence_page=1,
        chunk_id=page.chunk_id,
        grounding_status=hit.status,
        **conditions,
    )
    result, audit = verify(record, [page], [], sample_names=names, pdf_v3=True)
    assert result.evidence_quote == audit["quote"] == quote
    assert (result.grounding_status == "pass") == bool(audit["evidence_score"])
    return result, audit


SERIES = "AX gave discharge capacities of 142, 130, and 105 mAh/g at 25, 100, and 400 mA/g, respectively."


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize(
    "axis",
    [
        "25, 100, and 400 mA/g",
        "0.025, 0.1 and 0.4 A/g",
        "25 mA/g, 100 mA/g and 400 mA/g",
    ],
)
def test_position_in_current_list(index, axis):
    text = SERIES.replace("25, 100, and 400 mA/g", axis)
    values = [142, 130, 105]
    currents = [25, 100, 400]
    result, audit = bind(text, values[index], current_density_mA_g=currents[index])
    assert result.current_density_mA_g == currents[index]
    assert audit["sample_binding"] == "ordered_protocol"
    assert audit["protocol_position"] == {
        "field": "current_density_mA_g",
        "index": index + 1,
        "count": 3,
        "value": currents[index],
    }
    for other in set(currents) - {currents[index]}:
        wrong, _ = bind(text, values[index], current_density_mA_g=other)
        assert wrong.grounding_status != "pass" and wrong.current_density_mA_g is None


def test_shared_c_rate_unit_and_position():
    text = SERIES.replace("25, 100, and 400 mA/g", "0.1, 0.5, and 1 C")
    assert bind(text, 130, c_rate=0.5)[0].c_rate == 0.5
    assert bind(text, 130, c_rate=1)[0].grounding_status != "pass"


@pytest.mark.parametrize(
    "text",
    [
        SERIES.replace(", respectively", ""),
        SERIES.replace("25, 100, and 400", "25 and 400"),
        SERIES.replace("25, 100, and 400", "25, 25, and 400"),
        SERIES.replace("25, 100, and 400", "25 mA/g, 100 A/g, and 400"),
        SERIES.replace("25, 100, and 400", "25, -100, and 400"),
        SERIES.replace("25, 100, and 400", "25 to 100 and 400"),
        SERIES.replace("25, 100, and 400", "25, 100, and about 400"),
        SERIES.replace("AX", "The two samples"),
        SERIES.replace("AX", "AX and BX"),
        SERIES.replace("AX", "BX"),
        SERIES.replace("at 25", "at approximately 25"),
        SERIES.replace("respectively", "respectively, in reverse order"),
        SERIES.replace("142, 130", "142, 105"),
        SERIES.replace("400 mA/g", "400 mA/g/s"),
        SERIES.replace("AX", "AX-1"),
    ],
)
def test_ambiguous_protocol_not_accepted(text):
    r, _ = bind(text, 105, current_density_mA_g=400)
    assert r.grounding_status != "pass"


def test_comparison_clauses_keep_their_own_subject_and_rate():
    text = "AX delivered a capacity of 141 mAh/g at 2C while BX and CX delivered 95 mAh/g and 91 mAh/g at 1C, respectively."
    for name, value, rate in [("AX", 141, 2), ("BX", 95, 1), ("CX", 91, 1)]:
        result, _ = bind(text, value, name, c_rate=rate)
        assert result.c_rate == rate
        assert bind(text, value, name, c_rate=3 - rate)[0].grounding_status != "pass"
        for other in {"AX", "BX", "CX"} - {name}:
            assert bind(text, value, other, c_rate=rate)[0].grounding_status != "pass"


def test_comparator_temperature_cannot_leak_into_observation():
    text = "AX delivered 141 mAh/g while BX delivered 95 mAh/g at 29 °C."
    r, a = bind(text, 141, temperature_C=29)
    assert r.temperature_C is None and a["unverified_conditions"]["temperature_C"] == 29


def test_repeated_value_on_both_sides_is_not_a_unique_binding():
    text = "AX delivered 141 mAh/g while BX delivered 141 mAh/g at 29 °C."
    assert bind(text, 141)[0].grounding_status != "pass"


def test_missing_control_subject_cannot_reuse_the_main_subject():
    text = "AX delivered 141 mAh/g while the other electrode delivered 95 mAh/g."
    assert bind(text, 95)[0].grounding_status != "pass"


def test_printed_unit_and_phase_prime_variants_keep_stoichiometry():
    text = "P'3-Na1/2MnO2 exhibited a capacity of 139 mAh g^-1."
    source = "P’3-Na1/ 2MnO2 exhibited a capacity of 139 mAh g−1."
    assert bind(text, 139, "P'3-Na1/2MnO2", source=source)[0].grounding_status == "pass"
    for bad in [
        source.replace("1/ 2", "1/ 3"),
        source.replace("’", ""),
        source.replace("−1", "−2"),
    ]:
        assert bind(text, 139, "P'3-Na1/2MnO2", source=bad)[0].grounding_status != "pass"


def test_repeated_capacity_units_do_not_hide_mismatched_current_order():
    text = SERIES.replace("142, 130,", "142 mAh/g, 130 mAh/g,")
    assert bind(text, 130, current_density_mA_g=100)[0].current_density_mA_g == 100
    assert bind(text, 130, current_density_mA_g=400)[0].grounding_status != "pass"


def test_unknown_or_reversed_order_cannot_assign_last_current_to_first_sample():
    text = SERIES.replace("AX", "AX, BX, and CX")
    assert bind(text, 142, current_density_mA_g=400)[0].grounding_status != "pass"
    text = SERIES.replace("25, 100, and 400 mA/g", "1 C, 2 C, and 3 C").replace(
        "respectively", "respectively, in reverse order"
    )
    assert bind(text, 142, c_rate=1)[0].grounding_status != "pass"


def test_a_short_quote_cannot_borrow_the_other_clauses_sample():
    quote = "delivered 95 mAh/g at 1 C"
    text = "AX delivered 141 mAh/g while the control " + quote + "."
    assert bind(quote, 95, source=text, c_rate=1)[0].grounding_status != "pass"


def test_prose_does_not_change_an_explicitly_ordered_protocol():
    r, a = bind(SERIES, 142, current_density_mA_g=400)
    assert "current_density_mA_g_mismatch" in a["review_reasons"]
    assert not a["condition_sources"]
    assert r.current_density_mA_g is None


def test_a_list_referencing_unnamed_samples_is_not_sufficient():
    text = (
        "The discharge capacities of the three samples are 140, 133, and 121 mAh/g, respectively."
    )
    for value in [140, 133, 121]:
        r, a = bind(text, value)
        assert r.grounding_status != "pass"
        assert "sample_not_located" in a["review_reasons"]


@pytest.mark.parametrize("figure", ["Fig. 8(c)", "Figure 12", "Fig. S7d"])
def test_figure_pointer_before_respectively_preserves_order(figure):
    text = (
        "AX gave capacities of 150 mAh/g, 115 mAh/g and 90 mAh/g "
        f"at 0.2 C, 1 C and 2 C ({figure}), respectively."
    )
    result, audit = bind(text, 115, c_rate=1)
    assert result.c_rate == 1 and audit["protocol_position"]["index"] == 2
    assert bind(text, 115, c_rate=2)[0].grounding_status != "pass"
    unsafe = text.replace(figure, "Fig. 8(c), reverse order")
    assert bind(unsafe, 115, c_rate=1)[0].grounding_status != "pass"


@pytest.mark.parametrize("axis", ["20 and 40 °C", "5 and 10 cycles", "2 and 4 V"])
def test_other_condition_lists_are_not_current_or_rate_axes(axis):
    from backend.infrastructure.ingestion.llm_extraction.grounding import measurement_values
    from backend.infrastructure.ingestion.llm_extraction.pdf_binding import has_protocol_series

    text = f"AX gave capacities of 130 and 110 mAh/g at {axis}, respectively."
    assert not has_protocol_series(text, measurement_values(text, "specific_capacity"))


@pytest.mark.parametrize(
    "axis",
    ["-25, 100 and 400", "25, -100 and 400", "about 25, 100 and 400", "25 to 100 and 400"],
)
def test_broken_axis_with_explicit_capacities_cannot_fall_back_to_last_unit(axis):
    text = (
        "AX gave capacities of 142 mAh/g, 130 mAh/g and 105 mAh/g "
        f"at {axis} mA/g, respectively."
    )
    r, audit = bind(text, 142, current_density_mA_g=400)
    assert r.grounding_status != "pass"
    assert "protocol_order_unresolved" in audit["review_reasons"]
