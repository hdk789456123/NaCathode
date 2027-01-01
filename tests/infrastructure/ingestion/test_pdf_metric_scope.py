import pytest

from backend.infrastructure.ingestion.llm_extraction.dual_evidence import verify
from backend.infrastructure.ingestion.llm_extraction.grounding import ground_value
from backend.infrastructure.ingestion.llm_extraction.router import Chunk
from backend.infrastructure.ingestion.llm_extraction.runner import dedupe_measurements
from backend.infrastructure.ingestion.llm_extraction.schemas import (
    CANONICAL_UNITS,
    MeasurementRecord,
)


def check(quote, value=135, prop="specific_capacity", *, page=None, **kw):
    p = Chunk("p", 1, "text", page or quote, "page1")
    g = ground_value(value, quote, [p], property_name=prop)
    r = MeasurementRecord(
        paper_id="p",
        material_mention="AX",
        property=prop,
        value=value,
        unit=CANONICAL_UNITS[prop],
        evidence_quote=quote,
        evidence_page=1,
        chunk_id=p.chunk_id,
        grounding_status=g.status,
        **kw,
    )
    return verify(r, [p], [], sample_names={"AX"}, pdf_v3=True)


@pytest.mark.parametrize(
    "q",
    [
        "AX has an initial charging capacity of 135 mAh/g with a retention of 95%.",
        "The charge capacity of AX declines to 135 mAh/g.",
        "AX gave a charge specific capacity of 135 mAh/g and discharge capacity of 120 mAh/g.",
        "AX delivered 135 mAh/g for charge and 120 mAh/g for discharge.",
        "AX has a charge capacity of 135 mAh/g. AX also exhibits a reversible capacity of 120 mAh/g.",
        "AX 的充电容量为 135 mAh/g。",
    ],
)
def test_charge_is_not_a_discharge_measurement(q):
    r, a = check(q)
    assert r.grounding_status != "pass"
    assert "charge_capacity_not_discharge" in a["review_reasons"]


def test_truncated_charge_claim_uses_source():
    r, a = check(
        "capacity of AX declines to 135 mAh/g",
        page="The charge capacity of AX declines to 135 mAh/g.",
    )
    assert r.grounding_status != "pass" and "charge_capacity_not_discharge" in a["review_reasons"]


@pytest.mark.parametrize(
    "q",
    [
        "AX gave a charge specific capacity of 145 mAh/g and discharge capacity of 135 mAh/g.",
        "AX delivered 145 mAh/g for charge and 135 mAh/g for discharge.",
        "AX delivered 135 mAh/g in a charge/discharge test.",
        "The discharge capacity of AX is 135 mAh/g.",
        "The reversible capacity of AX is 135 mAh/g.",
    ],
)
def test_keep_discharge_and_neutral_descriptions(q):
    r, _ = check(q)
    assert r.grounding_status == "pass"


def test_recovery_is_separate_from_cycling_even_when_numbers_match():
    a, audit = check("AX showed a capacity recovery rate of 95%.", 95, "capacity_retention")
    b, _ = check(
        "AX showed a capacity retention of 95% after 150 cycles.",
        95,
        "capacity_retention",
        cycle_number=150,
    )
    assert audit["retention_basis"] == "rate_recovery" and a.grounding_status != "pass"
    assert b.grounding_status == "pass" and len(dedupe_measurements([a, b])[0]) == 2


def test_different_denominators():
    a, _ = check(
        "AX delivered 250 Wh/kg based on the total mass of cathode and anode active materials.",
        250,
        "energy_density",
        cell_type="full",
    )
    b, _ = check(
        "AX delivered 250 Wh/kg based on the mass of cathode materials.",
        250,
        "energy_density",
        cell_type="full",
    )
    assert a.mass_basis == "both_electrodes" and a.grounding_status != "pass"
    assert b.mass_basis == "cathode" and b.grounding_status == "pass"
    assert len(dedupe_measurements([a, b])[0]) == 2


def test_cell_type_conflict():
    r, a = check("The full cell with AX delivered 135 mAh/g.", cell_type="half")
    assert "cell_type_mismatch" in a["review_reasons"] and r.grounding_status != "pass"


def test_ambiguous_full_cell_energy_not_treated_as_cathode_mass():
    r, a = check(
        "The full cell with AX delivered 250 Wh/kg.", 250, "energy_density", cell_type="full"
    )
    assert "unknown_full_cell_mass_basis" in a["review_reasons"] and r.grounding_status != "pass"


@pytest.mark.parametrize(
    "raw,proposed,expected",
    [
        ("return from 2000 to 100 mA g-1 progressively", 100, 100),
        ("reset from 2 to 0.1 A/g", 100, 100),
        ("return from 2000 to 100 mA/g", 2000, None),
        ("from 2000 to 100 mA/g", 100, None),
        ("return from 2000 to 100 mA/g or 150 mA/g", 100, None),
    ],
)
def test_return_current_is_directional(raw, proposed, expected):
    from backend.infrastructure.ingestion.llm_extraction.normalize import normalize_current_density

    assert normalize_current_density(proposed, raw) == expected


@pytest.mark.parametrize(
    "description",
    [
        "cathode and anode",
        "cathode active material and anode",
        "both electrodes",
        "anode + cathode",
    ],
)
def test_total_mass_is_not_cathode_only(description):
    r, a = check(
        f"AX had an energy density of 250 Wh/kg based on the mass of {description}.",
        250,
        "energy_density",
        cell_type="full",
    )
    assert "non_cathode_mass_basis" in a["review_reasons"] and r.mass_basis == "both_electrodes"


def test_mixed_charge_discharge_pair():
    sentence = "AX showed charge and discharge capacities of 145 mAh/g and 135 mAh/g, respectively."
    assert check(sentence, 145)[0].grounding_status != "pass"
    assert check(sentence, 135)[0].grounding_status == "pass"


def test_separate_recovery_and_cycling():
    q = "AX showed a capacity recovery rate of 95% and a capacity retention of 85% after 100 cycles."
    assert check(q, 95, "capacity_retention")[0].grounding_status != "pass"
    r, _ = check(q, 85, "capacity_retention", cycle_number=100)
    assert r.retention_basis == "cycling" and r.grounding_status == "pass"
