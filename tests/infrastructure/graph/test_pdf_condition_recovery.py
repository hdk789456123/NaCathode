"""Isolation and attribution checks for offline G3."""

from copy import deepcopy

import pytest

from backend.infrastructure.graph.pdf_condition_recovery import (
    CURRENT,
    CYCLE,
    HIGH,
    LABEL,
    LOW,
    RATE,
    TEMP,
    locate,
    recover,
)

MAIN = "Fig. 3a. NFM delivered an initial capacity of 129 mAh/g at 0.1 C."
TEST = "Galvanostatic tests of the cells used a voltage window of 2.0–4.2 V at room temperature."


def measurement(quote=MAIN, **overrides):
    return {
        "paper_id": "p",
        "material_mention": "NFM",
        "property": "specific_capacity",
        "unit": "mAh/g",
        "value": 129,
        "cell_type": "half",
        LOW: 2,
        HIGH: 4.2,
        RATE: 0.1,
        "evidence_page": 5,
        "evidence_quote": quote,
        **overrides,
    }


def derive(row, protocols, fields=(TEMP,), **kwargs):
    refs = [dict(page=n, quote=q, fields=fields) for n, q in enumerate(protocols, 1)]
    data = {e["page"]: e["quote"] for e in refs}
    data[5] = row["evidence_quote"]
    return recover({**row, "reported_evidence": refs}, fields, lambda paper, pg: data[pg], **kwargs)


def test_qualitative_cross_page_and_offsets():
    row = measurement()
    before = deepcopy(row)
    patch, reason = derive(row, [TEST])
    assert row == before
    assert set(patch) == {LABEL} and patch[LABEL]["recovered"] == "room_temperature"
    assert patch[LABEL]["cross_page"] and reason == {TEMP: "qualitative_only"}
    assert [x["page"] for x in patch[LABEL]["evidence"]] == [5, 1]
    assert (
        derive(row, [TEST.replace("room", "ambient")])[0][LABEL]["recovered"]
        == "ambient_temperature"
    )
    assert derive(measurement(temperature_C=0), [TEST]) == ({}, {})


@pytest.mark.parametrize(
    "phrase",
    [
        "Half-cell galvanostatic tests at 0.1 C and 0.5 C at 25 °C.",
        "Electrochemical tests at 0.1 C at 20–60 °C.",
        "After exposure to 25 °C the cells were cycled at 0.1 C.",
        "Full-cell galvanostatic tests at 0.1 C at 25 °C.",
        "EIS tests at 0.1 C at 25 °C.",
        "Aged NFM galvanostatic tests at 0.1 C at 25 °C.",
        "NFM-Ti galvanostatic tests at 0.1 C at 25 °C.",
        "NFM formation tests at 0.1 C at 25 °C.",
        "Galvanostatic tests after 50 cycles at 0.1 C at 25 °C.",
        "NFM was dried at 25 °C before galvanostatic tests at 0.1 C.",
        "Galvanostatic tests of NFM and NFM-Ti at 0.1 C at room temperature.",
    ],
)
def test_scope_ambiguity(phrase):
    assert not derive(measurement(), [phrase], samples=["NFM", "NFM-Ti"])[0]


def test_conflict_and_cells():
    assert not derive(measurement(), [TEST, TEST.replace("room temperature", "30 °C")])[0]
    assert not derive(measurement(), [TEST], mixed_cells=True)[0]
    assert not derive(measurement(cell_type="unknown"), [TEST])[0]
    assert not derive(measurement(cell_type="full"), [TEST.replace("cells", "cells vs. Na+/Na")])[0]
    assert derive(measurement(), [TEST.replace("cells", "half-cells")], mixed_cells=True)[0]


def test_locate_unique_in_original_text_only():
    text = "x 2.0 − 4.3 V y"
    hit = locate(text, 2, "2.0-4.3 V")
    assert hit["quote"] == text[hit["start"] : hit["end"]] == "2.0 − 4.3 V"
    assert not locate(text * 2, 2, "2.0-4.3 V")
    assert not locate(text, 2, "x ... y")
    assert not recover(measurement(), [TEMP], lambda p, n: "missing")[0]


def test_explicit_rate_density_pair_without_guessing():
    quote = "Galvanostatic tests used 0.1 C (17.3 mA g− 1) in a voltage window of 2–4.2 V."
    patch, _ = derive(measurement(), [quote], [CURRENT])
    assert patch[CURRENT]["recovered"] == 17.3
    assert not derive(measurement(), [quote.replace("0.1 C", "1 C =")], [CURRENT])[0]
    assert not derive(measurement(), [quote.replace("4.2", "4.5")], [CURRENT])[0]


def test_voltage_pair_atomic():
    test = "Galvanostatic tests at 0.1 C in a voltage window of 2–4.2 V."
    row = measurement(voltage_low_V=None, voltage_high_V=None)
    assert set(derive(row, [test], [LOW, HIGH])[0]) == {LOW, HIGH}
    assert not derive(row, [test], [LOW])[0]
    assert not derive({**row, LOW: 1.5}, [test], [HIGH])[0]
    assert not derive(row, [test, test.replace("4.2", "4.5")], [LOW, HIGH])[0]


def test_gitt_pulse_requires_matching_protocol():
    test = "GITT measurements used 0.2 C current pulses."
    row = measurement(
        "GITT diffusion coefficient for NFM", property="diffusion_coefficient", c_rate=None
    )
    assert derive(row, [test], [RATE])[0][RATE]["recovered"] == 0.2
    assert not derive({**row, "evidence_quote": "Diffusion coefficient from CV"}, [test], [RATE])[0]
    assert derive(measurement(c_rate=None), [test], [RATE])[0][RATE]["recovered"] == 0.1
    assert not derive(measurement("NFM delivered 129 mAh/g", c_rate=None), [test], [RATE])[0]


@pytest.mark.parametrize(
    "qualifier,field,value",
    [
        ("at 0.1 C", RATE, 0.1),
        ("after 200 cycles", CYCLE, 200),
        ("at 0.2 A/g", CURRENT, 200),
        ("at − 20 °C", TEMP, -20),
    ],
)
def test_direct_single_quantity(qualifier, field, value):
    row = measurement("NFM delivered 129 mAh g− 1 " + qualifier, **{field: None})
    assert derive(row, [], [field])[0][field]["recovered"] == value
    assert not derive({**row, "value": 81}, [], [field])[0]


@pytest.mark.parametrize(
    "suffix", ["at 0.1 C and 1 C", "at 0.1, 1 C", "at 1 C = 110 mA/g", "and 90 mAh/g at 2 C"]
)
def test_ambiguous_local(suffix):
    assert not derive(measurement("NFM delivered 129 mAh/g " + suffix, c_rate=None), [], [RATE])[0]


def test_one_hop_same_panel_only():
    text = "NFM half-cell galvanostatic tests were conducted at 0.1 C at 25 °C."
    peer = measurement(
        "Fig. 3a. Initial NFM capacity at 0.1 C.",
        temperature_C=25,
        reported_evidence=[dict(page=2, quote=text, fields=[TEMP])],
    )

    def check(donor):
        pages = {2: text, 5: MAIN + " " + donor["evidence_quote"]}
        return recover(measurement(), [TEMP], lambda p, n: pages[n], peers=[("src", donor)])[0]

    assert check(peer)[TEMP]["donor"] == "src"
    for key, value in [
        ("paper_id", "other"),
        ("material_mention", "NFM-2"),
        ("cell_type", "full"),
        (RATE, 0.5),
        (TEMP, None),
        ("cycle_number", 4),
        ("evidence_quote", "Fig. 3b. Initial NFM capacity."),
        ("evidence_quote", "Fig. 3a. NFM returned to 0.1 C."),
    ]:
        assert not check({**peer, key: value})


@pytest.mark.parametrize(
    "text",
    [
        "NFM sequentially delivers capacities of 109.9, 105.2, and 102.6 mAh/g at 0, -10, and -20 °C.",
        "The capacity retentions of NFM at 0, -10, and -20 °C are 85.3, 84.9, and 84.4% after 300 cycles at 0.2 C successively",
        "NFM delivered 129 mAh/g at 0.1, 1 C.",
    ],
)
def test_series_not_collapsed_to_last_value(text):
    row = measurement(text, c_rate=None, temperature_C=None)
    if "109.9" in text:
        row["value"] = 102.6
    if "84.4" in text:
        row.update(value=84.4, property="capacity_retention", unit="%")
    assert not derive(row, [], [TEMP, RATE])[0]
