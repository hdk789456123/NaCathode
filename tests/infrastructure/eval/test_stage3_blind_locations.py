"""Synthetic-only coverage of blinded PDF navigation and numerical hints."""

import pytest

from scripts.prepare_stage3_blind_locations import candidates, normalize
from scripts.stage3_review_pages import page_link, verify_pages


@pytest.mark.parametrize(
    "text,prop,value",
    [
        ("100 mA h g⁻¹", "specific_capacity", 100),
        ("capacity retention 85%", "capacity_retention", 85),
        ("an initial coulombic efficiency of 91%", "initial_coulombic_efficiency", 91),
        ("3.2 V average voltage", "average_voltage", 3.2),
        ("290 Wh kg⁻¹", "energy_density", 290),
        ("2.5 × 10⁻¹¹ cm² s⁻¹", "diffusion_coefficient", 2.5e-11),
    ],
)
def test_units(text, prop, value):
    (hit,) = candidates(normalize(text))
    assert (hit["property"], hit["value"]) == (prop, value)


def test_ambiguous_and_unrelated_numbers():
    assert not candidates("50% solvent at 2.7 V")
    (hit,) = candidates("initial coulombic efficiency and retention of 89%")
    assert "percent_type_ambiguous" in hit["flags"]


def test_hints_never_set_conditions():
    (hit,) = candidates("previous theoretical anode capacity of 123 mAh/g at 20 mA/g")
    assert hit["nearby_only"]["current_density_mA_g"] == ["20 mA/g"]
    assert set(hit["flags"]) >= {"possible_theory", "check_electrode", "possible_other_study"}
    assert "current_density_mA_g" not in hit
    assert "material_mention" not in hit


def test_matches_are_not_deduplicated():
    assert len(candidates("A 50 mAh/g, B 50 mAh/g")) == 2


def test_no_hit_page_is_required():
    page = {"paper_id": "test", "physical_page": 1, "candidates": 0}
    verify_pages({"test": 1}, [page], [])
    with pytest.raises(ValueError):
        verify_pages({"test": 2}, [page], [])
    with pytest.raises(ValueError):
        verify_pages({"test": 1}, [page, page], [])


def test_location_bindings():
    page = {"paper_id": "test", "physical_page": 1, "candidates": 1}
    item = {"paper_id": "test", "page": 1, "id": "a"}
    verify_pages({"test": 1}, [page], [item])
    for items in [[], [item, item], [dict(item, page=2)], [dict(item, paper_id="other")]]:
        with pytest.raises(ValueError):
            verify_pages({"test": 1}, [page], items)


def test_link_escapes_path(tmp_path):
    assert 'href="../a%20%23%22.pdf#page=7"' in page_link(
        tmp_path / 'a #".pdf', tmp_path / "nav", 7
    )
