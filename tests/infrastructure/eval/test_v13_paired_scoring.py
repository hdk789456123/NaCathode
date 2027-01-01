"""Paired synthetic record and numeric-answer cases for the v1.3 preparation."""

from dataclasses import replace

import pytest

from backend.infrastructure.eval.v13_extraction_scoring import Record
from backend.infrastructure.eval.v13_stats import Unit, compare


def row(key, rate=None, *, paper="p", value=100):
    return Record(
        key, "entity", "specific_capacity", value, "mAh/g", {"c_rate": rate}, paper_id=paper
    )


def graph(gold, before, after, links):
    from backend.infrastructure.eval.v13_paired_scoring import score_recovery

    return score_recovery(Unit("p", ("source",), len(gold)), gold, before, after, links)


def test_gains_and_losses_remain_visible_when_difference_zero():
    gold = [row("a", 1), row("b"), row("c", 3), row("d", 4)]
    before = [row("x"), row("y"), row("z"), row("extra")]
    after = [row("extra", 4), row("z", 9), row("y", 2), row("x", 1)]
    links = {"x": "a", "y": "b", "z": "c", "extra": None}
    scores, detail = graph(gold, before, after, links)
    assert detail["gained"] == ["a"]
    assert detail["lost"] == ["b"]
    assert detail["still_incomplete"] == ["c", "d"]
    assert detail["added_fields"] == dict(correct=1, incorrect=1, unknown=2, precision=0.5)
    runs = {arm: {"p": result} for arm, result in scores.items()}
    report = compare("G", [Unit("p", ("source",), 4)], runs, seed=42)
    assert report["totals"] == [[1, 4], [1, 4]]
    assert report["difference"] == 0


def test_cannot_reassign_rows_after_recovery():
    scores, detail = graph(
        [row("a", 1), row("b", 2)],
        [row("x"), row("y")],
        [row("x", 2), row("y", 1)],
        {"x": "a", "y": "b"},
    )
    assert scores["G3"].hits == 0 and detail["added_fields"]["incorrect"] == 2


@pytest.mark.parametrize(
    "change",
    [
        dict(key="other"),
        dict(material="other"),
        dict(unit="%"),
        dict(property="other"),
        dict(paper_id="other"),
        dict(value=100.1),
        dict(conditions={"c_rate": 0}),
        dict(conditions={"c_rate": None}),
        dict(conditions={}),
        dict(conditions={"c_rate": True}),
    ],
)
def test_only_missing_conditions_may_change(change):
    before = row("x", 1)
    with pytest.raises(ValueError):
        graph([row("a", 1)], [before], [replace(before, **change)], {"x": "a"})


@pytest.mark.parametrize("links", [{}, {"x": "a", "y": "a"}, {"x": "a", "y": "unknown"}])
def test_invalid_frozen_assignments(links):
    with pytest.raises(ValueError):
        graph([row("a")], [row("x"), row("y")], [row("x"), row("y")], links)


def test_missing_reference_and_duplicate_row():
    from backend.infrastructure.eval.v13_paired_scoring import score_recovery

    with pytest.raises(ValueError, match="denominator"):
        score_recovery(Unit("p", ("s",), 2), [row("a")], [], [], {})
    with pytest.raises(ValueError, match="duplicate"):
        graph([row("a")], [row("x"), row("x")], [row("x")], {"x": "a"})


def test_missing_predictions_and_zero_field_denominator():
    scores, details = graph([row("a", 1)], [], [], {})
    assert scores["G3"].hits == 0 and details["still_incomplete"] == ["a"]
    assert details["added_fields"]["precision"] is None


def answer(predictions, **kwargs):
    from backend.infrastructure.eval.v13_paired_scoring import score_numeric

    return score_numeric([row("a", 1), row("b", 2, value=80)], predictions, **kwargs)


def test_numeric_partial_credit_reaches_primary_score():
    good = [row("x", 1), row("y", 2, value=80)]
    assert answer(good[::-1])[0].hits == 1
    for pred in [good[:1], [row("x", 1), row("y", 1)]]:
        score, detail = answer(pred)
        assert score.hits == 0.5 and detail["matched"] == 1 and detail["partial"]
    assert answer([row("x", 2), row("y", 1, value=80)])[1]["matched"] == 0
    assert answer([*good, row("z", 1, value=41)])[0].hits == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "change",
    [
        dict(material="other"),
        dict(unit="%"),
        dict(property="other"),
        dict(paper_id="other"),
        dict(value=0),
        dict(conditions={}),
        dict(value=float("nan")),
    ],
)
def test_mismatches_never_score_full_credit(change):
    assert answer([row("x", 1), replace(row("y", 2, value=80), **change)])[0].hits <= 0.5


def test_single_target_and_shared_source_pairing():
    from backend.infrastructure.eval.v13_paired_scoring import score_numeric

    single = score_numeric([row("a", 0)], [row("x", 0)])[0]
    fail = answer([], status="failed", error="timeout")[0]
    partial = answer([row("x", 1)])[0]
    report = compare(
        "Q",
        [Unit("1", ("p",)), Unit("2", ("p",))],
        {"Q6": {"1": single, "2": partial}, "Q4": {"1": single, "2": fail}},
        seed=42,
    )
    assert report["clusters"] == 1 and report["failures"] == [0, 1]
    assert report["paired"] == dict(q6_higher=1, q4_higher=0, tied=1)
    assert report["difference"] == 0.25


def test_two_papers_do_not_exchange_conditions():
    from backend.infrastructure.eval.v13_paired_scoring import score_numeric

    targets = [row("a", 1), row("b", 2, paper="p2")]
    assert score_numeric(targets, targets)[0].hits == 1
    assert score_numeric(targets, [row("x", 2), row("y", 1, paper="p2")])[0].hits == 0


def test_partial_credit_penalizes_extra_answers():
    one = [row("x", 1)]
    assert answer(one)[1]["target_credit"] == 0.5
    both = one + [row("y", 2, value=80)]
    assert answer(both + [row("z", 1)])[1]["target_credit"] == pytest.approx(2 / 3)
    assert answer(both, status="invalid")[1]["target_credit"] == 0
    for value, unit, ok in [(20.1, "mAh/g", True), (20, "%", False), (21, "mAh/g", False)]:
        result, detail = answer(both, expected=(20, "mAh/g"), actual=(value, unit))
        assert result.hits == pytest.approx(1 if ok else 2 / 3)
        assert detail["derived_within_tolerance"] is ok


def test_unknown_recovery_is_not_a_known_field_regression():
    g = replace(row("g", 1), conditions={"c_rate": 1, "temperature_C": None})
    after = replace(g, conditions=dict(g.conditions, temperature_C=25))
    scores, detail = graph([g], [g], [after], {"g": "g"})
    assert scores["G3"].hits == 1 and not detail["lost"]
    assert detail["known_fields"] == dict(before=1, after=1, references=1)
    assert detail["added_fields"]["unknown"] == 1


@pytest.mark.parametrize("status", ["invalid", "indeterminate"])
def test_unusable_answer_is_zero_even_with_matching_fragments(status):
    score, details = answer([row("x", 1), row("y", 2, value=80)], status=status)
    assert score.hits == 0 and not score.failed and details["status"] == status


@pytest.mark.parametrize(
    "status,error,pred",
    [
        ("unrun", None, []),
        ("failed", None, []),
        ("failed", "timeout", [row("x")]),
        ("success", "timeout", []),
        ("unknown", None, []),
    ],
)
def test_unrun_and_conflicting_execution_status_block_comparison(status, error, pred):
    with pytest.raises(ValueError):
        answer(pred, status=status, error=error)


@pytest.mark.parametrize("field", ["before", "after", "gold"])
def test_even_unlinked_rows_and_missed_references_belong_to_this_paper(field):
    inputs = dict(gold=[row("g")], before=[row("x")], after=[row("x")], links={"x": None})
    inputs[field] = [replace(inputs[field][0], paper_id="other")]
    with pytest.raises(ValueError, match="paper"):
        graph(**inputs)


def test_empty_reference_cannot_be_a_numeric_question():
    from backend.infrastructure.eval.v13_paired_scoring import score_numeric

    with pytest.raises(ValueError):
        score_numeric([], [], status="failed", error="timeout")


def test_correct_operands_do_not_rescue_wrong_difference_or_unit():
    records = [row("x", 1), row("y", 2, value=80)]
    for actual in [None, (20, "%"), (0, "mAh/g"), (True, "mAh/g")]:
        assert answer(records, expected=(20, "mAh/g"), actual=actual)[0].hits == pytest.approx(
            2 / 3
        )
    assert answer(records, expected=(20, "mAh/g"), actual=(20, "mAh/g"))[0].hits == 1
    assert answer(records[:1], expected=(20, "mAh/g"), actual=(20, "mAh/g"))[
        0
    ].hits == pytest.approx(2 / 3)


def test_wrong_assignment_does_not_give_field_credit():
    _, d = graph([row("g", 1, value=70)], [row("x")], [row("x", 1)], {"x": "g"})
    assert d["added_fields"]["unknown"] == 1 and d["added_fields"]["precision"] is None


def test_graph_protocol_requires_explicit_null_for_all_registered_fields():
    with pytest.raises(ValueError, match="schema"):
        graph([replace(row("g"), conditions={})], [row("x")], [row("x", 1)], {"x": "g"})


def test_failed_recovery_retains_reference_without_attributing_a_field_regression():
    from backend.infrastructure.eval.v13_paired_scoring import score_recovery

    unit = Unit("p", ("source",), 2)
    scores, details = score_recovery(
        unit,
        [row("a", 1), row("b", 2)],
        [row("x", 1)],
        [],
        {"x": "a"},
        status="failed",
        error="timeout",
    )
    assert scores["G3"].failed and scores["G3"].hits == 0 and scores["G2"].hits == 1
    assert details["lost"] is None and details["error"] == "timeout"
    runs = {arm: {"p": result} for arm, result in scores.items()}
    assert compare("G", [unit], runs, seed=7)["difference"] == -0.5


@pytest.mark.parametrize(
    "status,error,rows",
    [
        ("unrun", None, []),
        ("failed", "timeout", [row("x")]),
        ("failed", " ", []),
        ("success", "timeout", [row("x")]),
    ],
)
def test_inconsistent_graph_status_is_not_a_result(status, error, rows):
    from backend.infrastructure.eval.v13_paired_scoring import score_recovery

    with pytest.raises(ValueError):
        score_recovery(
            Unit("p", ("source",)),
            [row("a")],
            [row("x")],
            rows,
            {"x": "a"},
            status=status,
            error=error,
        )
