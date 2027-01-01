"""Synthetic tests for v1.3 complete-record matching."""

import pytest

from backend.infrastructure.eval.v13_extraction_scoring import (
    Record,
    complete_record_score,
    maximum_record_pairs,
)


def rec(key, value, *, material="M", unit="mAh/g", rate=1, cycle=100, paper="P"):
    return Record(
        key=key,
        paper_id=paper,
        material=material,
        property="specific_capacity",
        value=value,
        unit=unit,
        conditions={"c_rate": rate, "cycle_number": cycle},
    )


def test_maximum_matching_beats_greedy_choice():
    gold = [rec("g1", 100), rec("g2", 100.9)]
    pred = [rec("p1", 100), rec("p2", 99.1)]
    pairs = maximum_record_pairs(gold, pred)
    assert {(g.key, p.key) for g, p in pairs} == {("g1", "p2"), ("g2", "p1")}


def test_complete_record_requires_all_conditions_and_unit():
    gold = [rec("g", 100)]
    pred = [rec("p1", 100, rate=2), rec("p2", 100, unit="Wh/kg")]
    assert maximum_record_pairs(gold, pred) == []
    assert complete_record_score(gold, pred) == dict(
        tp=0, fp=2, fn=1, precision=0.0, recall=0.0, f1=0.0
    )


def test_missing_condition_is_a_distinct_nonmatch():
    gold = [rec("g", 100)]
    pred = [Record("p", "M", "specific_capacity", 100, "mAh/g", {"c_rate": 1}, paper_id="P")]
    assert maximum_record_pairs(gold, pred) == []


def test_zero_values_use_exact_equality():
    gold = [rec("g", 0)]
    assert maximum_record_pairs(gold, [rec("p", 0.0)]) != []
    assert maximum_record_pairs(gold, [rec("p", 0.01)]) == []


def test_duplicate_keys_and_invalid_counts_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        maximum_record_pairs([rec("x", 1), rec("x", 2)], [])


@pytest.mark.parametrize(
    ("n", "m", "expected"), [(0, 0, (None, None, None)), (1, 0, (None, 0, 0)), (0, 1, (0, None, 0))]
)
def test_zero_denominators_are_undefined(n, m, expected):
    r = complete_record_score([rec("g", 1)] * n, [rec("p", 1)] * m)
    assert (r["precision"], r["recall"], r["f1"]) == expected


def test_repeated_prediction_is_a_false_positive():
    r = complete_record_score([rec("g", 1)], [rec("a", 1), rec("b", 1)])
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 0)


@pytest.mark.parametrize("change", [dict(unit="Wh/kg"), dict(unit="MAh/g"), dict(material="m")])
def test_material_and_unit_mismatch_nonmatch(change):
    assert not maximum_record_pairs([rec("g", 1)], [rec("p", 1, **change)])


@pytest.mark.parametrize(
    "row",
    [
        rec("x", float("nan")),
        rec("x", True),
        rec("x", 1, rate=True),
        rec("x", 1, cycle=float("inf")),
        rec("", 1),
    ],
)
def test_invalid_rows_are_checked_even_if_other_arm_is_empty(row):
    with pytest.raises(ValueError):
        maximum_record_pairs([], [row])


def test_mixed_paper_inputs_are_rejected():
    from dataclasses import replace

    with pytest.raises(ValueError, match="paper"):
        maximum_record_pairs([rec("g", 100)], [replace(rec("p", 100), paper_id="other")])
