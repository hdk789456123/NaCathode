import json
from decimal import Decimal

import pytest

from scripts.sft_comparison import charge, score, split, summarize

REF = dict(
    material_mention="P2-NaMnO₂",
    property="specific_capacity",
    value=120,
    unit="mAh/g",
    c_rate=0.5,
    cycle_number=None,
)


def answer(*items):
    return json.dumps({"measurements": list(items)})


def test_prompt_has_no_label_and_is_unique():
    line = json.dumps(
        {
            "messages": [
                dict(role="system", content="instructions"),
                dict(role="user", content="excerpt"),
                dict(role="assistant", content=answer(REF)),
            ]
        }
    )
    prompts, truths = split(line)
    assert list(truths.values()) == [[REF]]
    assert "assistant" not in str(prompts) and "specific_capacity" not in str(prompts)
    with pytest.raises(ValueError, match="duplicate"):
        split(line + "\n" + line)


def test_format_neutral_matching_and_separate_schema():
    record = dict(REF, material_mention="P2 – NaMnO2", value="120.0", unit="mAh g⁻¹")
    s = score(answer(record), [REF])
    assert s["complete"] and not s["strict_complete"]
    s = score(answer(dict(REF, value=121)), [REF])
    assert s["value_unit_1pct"] and not s["complete"]
    assert not score(answer(dict(REF, unit="Ah/g")), [REF])["core"]
    assert not score(answer(dict(REF, unit="MAh/g")), [REF])["core"]


def test_condition_denominators_and_extras():
    s = score(answer(dict(REF, c_rate=None, cycle_number=50)), [REF])
    assert s["core"] and not s["complete"] and not s["cycle_number_null"]
    assert not score(answer(REF, REF), [REF])["correct"]
    assert not score(answer(dict(REF, value=True)), [REF])["schema_ok"]
    assert not score(answer({k: v for k, v in REF.items() if k != "cycle_number"}), [REF])[
        "complete"
    ]
    stats = summarize([s, score(answer(), []), score(answer(REF), []), score("broken", [])])
    assert stats["empty"] == stats["missing_invalid"] == stats["false_fill"] == [1, 3]
    assert stats["c_rate_given"] == [0, 1]


@pytest.mark.parametrize("bad", ['{"measurements":[],"measurements":[]}', "NaN", "json\n{}\n", ""])
def test_invalid_is_not_a_correct_negative(bad):
    s = score(bad, [])
    assert not s["json_ok"] and not s["empty"] and s["missing_invalid"]


def test_upper_reservation():
    assert sum(charge(g, 1024, 256) * 95 for g in "BC") == Decimal("0.447488")
    with pytest.raises(ValueError):
        charge("B", -1, 1)


def test_secondary_suffix_diagnostic_keeps_sample_and_cell_qualifiers():
    from scripts.sft_sensitivity import variant

    assert variant("NFM electrode", "NFM") == "generic_suffix"
    assert variant("pristine NFM", "NFM") == "other_expansion"
    assert variant("NFM||HC", "NFM") == "other_expansion"
    assert variant("NFM", "NFM@C") == "different_or_short"
