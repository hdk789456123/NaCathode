"""Synthetic examples for the paper-disjoint 14B evaluation."""

from decimal import Decimal

import pytest

from scripts import prepare_nacathode_14b as prep
from scripts import sft_14b as ev
from scripts.prepare_nacathode_sft import example

A = dict(
    material_mention="NFM", property=prep.CAP, value=120, unit="mAh/g", c_rate=1, cycle_number=None
)
B = dict(A, value=90, c_rate=2)
TEXT = "NFM delivered 120 and 90 mAh/g at 1 and 2 C, respectively."


def test_no_partial_or_swapped_condition_labels():
    rows = [("a", A), ("b", B)]
    numbers = prep.fields(TEXT)
    assert prep.align(TEXT, prep.CAP, rows, numbers) == [(A, "a"), (B, "b")]
    assert not prep.align(TEXT, prep.CAP, rows[:1], numbers)
    swapped = [("a", dict(A, c_rate=2)), ("b", dict(B, c_rate=1))]
    assert not prep.align(TEXT, prep.CAP, swapped, numbers)
    assert not prep.align(TEXT, prep.CAP, rows + [swapped[0]], numbers)


def span(paper, r):
    s = f"NFM delivered {r['value']} mAh/g at {r['c_rate']} C."
    meta = dict(
        paper_id=paper,
        source_sha256="pdf",
        anchor_sha256=prep.digest(s),
        measurement_ids=[str(r["value"])],
    )
    return ("simple", prep.CAP, s, [r], meta)


def test_pairs_are_training_only():
    rows = [span("p", A), span("p", B)]
    assert any(r[0] == "paired" for r in prep.choose(rows, "train"))
    for part in ["test", "val"]:
        assert all(r[0] == "simple" for r in prep.choose(rows, part))
    assert not list(prep.combine([rows[0], span("q", B)]))
    assert not list(prep.combine([rows[0], span("p", dict(B, c_rate=1))]))


def test_no_reference_or_identity_in_request():
    msgs = example(TEXT, prep.CAP, [A, B])["messages"]
    prompt, truth = ev.split(msgs)
    assert truth == [A, B]
    body = ev.payload(ev.BASELINE, dict(messages=prompt, key="local"))
    assert body["messages"] == msgs[:2] and "key" not in body
    assert body["enable_thinking"] is False
    with pytest.raises(ValueError):
        ev.split([msgs[0], dict(msgs[1], paper_id="local"), msgs[2]])


def test_same_limits_and_separate_rates():
    assert sum(ev.charge(g, 2048, 768) for g in ev.RATES) * 74 == Decimal("1.13664")
    for usage in [(2049, 10), (1, 769), (-1, 100), (1, True)]:
        with pytest.raises(ValueError):
            ev.charge("ft14", *usage)
    raw = dict(
        model="model",
        id="test",
        choices=[dict(message=dict(content="{}"), finish_reason="stop")],
        usage=dict(prompt_tokens=100, completion_tokens=10, total_tokens=110),
    )
    assert ev.parse(raw, "model", "ft14") == ("{}", Decimal(".00014"))
    with pytest.raises(ValueError):
        ev.parse(raw, "other", "ft14")
    raw["choices"][0]["message"]["reasoning_content"] = "reason"
    with pytest.raises(ValueError):
        ev.parse(raw, "model", "ft14")


def test_count_only_condition_errors_after_material_match():
    answer = example(TEXT, prep.CAP, [dict(B, c_rate=1)])["messages"][-1]["content"]
    stats = ev.aggregate([ev.score(answer, [A, B])])
    assert stats["condition_mismatch"] == 1 and stats["short"] == 1 and not stats["correct"]
    empty = ev.aggregate([ev.score('{"measurements":[]}', [])])
    assert empty["correct"] == 1 and empty["record_f1"] is None
