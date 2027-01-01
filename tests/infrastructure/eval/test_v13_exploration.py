import pytest

from scripts.v13_explore_qa import finalize
from scripts.v13_explore_report import numeric, passage_value
from scripts.v13_explore_review import parse, prompt
from scripts.v13_passages import select


def test_span_keeps_only_named_unicode_characters():
    q = "restrict the evidence to full.md line 2, characters 2–4 (one-based, inclusive)"
    assert select(q, ["other", "x氧₂%y", "other"]) == [{"line": 2, "text": "氧₂%"}]
    with pytest.raises(ValueError):
        select(q, ["", "xx"])


def test_exact_selected_lines():
    assert [r["text"] for r in select("use only lines 1, 3 of full.md.", ["a", "leak", "b"])] == [
        "a",
        "b",
    ]


def test_blind_review_and_invalid_output():
    req = prompt(
        {"question": "which?"},
        "Q6",
        {"answer": {"answer": "yes", "confidence": "high"}},
        {1: {"id": "internal", "text": "test"}},
    )
    assert not any(s in req[1]["content"] for s in ["confidence", "internal", "Q6"])
    assert parse({"finish": "stop", "content": '{"target":true}'}) is None
    assert (
        finalize("Q4", dict(finish="length", prediction={"answer": "partial"}), {})["status"]
        == "invalid"
    )


def test_units_zero_and_boolean():
    ref = {"value": 100, "unit": "mAh/g"}
    assert numeric({"value": 99, "unit": "mAh g⁻¹"}, ref)
    assert not numeric({"value": 100, "unit": "%"}, ref)
    assert not numeric({"value": 1e-10, "unit": "%"}, {"value": 0, "unit": "%"})
    assert not numeric({"value": True, "unit": "%"}, {"value": 1, "unit": "%"})
    assert not passage_value({"value": 3.01}, {"type": "aggregation", "answer": "3"})
    assert not passage_value({"value": 0}, {"type": "unanswerable"})


def test_descriptive_interval_and_reference_locator():
    from scripts.v13_evidence_breakdown import locator_tags
    from scripts.v13_summary import rate_interval

    assert rate_interval(0, 1) == "0.0% [0.0%, 79.3%]"
    assert rate_interval(1, 1) == "100.0% [20.7%, 100.0%]"
    with pytest.raises(ValueError):
        rate_interval(0, 0)
    assert locator_tags("pp7–8 Fig 4h") == ["全部", "图号或图注", "跨页标记（重复统计）"]
    assert locator_tags("Table 4") == ["全部", "表号"]
    assert locator_tags("") == ["全部", "其他或未指明"]
