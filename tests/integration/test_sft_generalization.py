import json

from scripts.sft_generalization import score, summarize

A = dict(
    material_mention="NFM",
    property="specific_capacity",
    value=100,
    unit="mAh/g",
    cycle_number=None,
    c_rate=1,
)
B = dict(A, c_rate=5, value=77)


def result(*items):
    return json.dumps(dict(measurements=items))


def test_unordered_bijection_and_surplus():
    assert score(result(B, A), [A, B])["correct"]
    r = score(result(A, A), [A, B])
    assert r["complete"] == 1 and not r["correct"]
    assert not score(result(A, A, B), [A, B])["correct"]


def test_condition_swap_and_loose_suffix():
    r = score(result(dict(A, c_rate=5), dict(B, c_rate=1)), [A, B])
    assert r["core"] == 2 and r["complete"] == 0
    r = score(result(dict(A, material_mention="NFM electrode")), [A])
    assert r["correct"] and not r["exact_correct"]
    assert not score(result(dict(A, material_mention="NFM@C")), [A])["correct"]


def test_empty_and_wrong_shapes():
    rows = [score("bad", []), score(result(A), []), score(result(), []), score(result(B), [A, B])]
    stats = summarize(rows)
    assert stats["correct"] == 1 and stats["false_fill"] == 1 and stats["invalid_empty"] == 1
    assert stats["short"] == 1 and stats["record_f1"] == 0.5
