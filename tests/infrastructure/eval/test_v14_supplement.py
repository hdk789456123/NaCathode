"""Synthetic checks for offline scoring, with no project data or network."""

from dataclasses import replace

import pytest

from backend.infrastructure.eval.v13_extraction_scoring import Record
from scripts.v14_supplement import grade, miss_reason, summary, timing


def test_extraction_diagnoses_first_missing_candidate_stage():
    gold = Record("g", "A", "specific_capacity", 100, "mAh/g", {"c_rate": 1}, paper_id="X")
    p = replace(gold, key="p", value=100.5)
    assert miss_reason(gold, [replace(p, value=103)], {}) == "metric_unit_value"
    assert miss_reason(gold, [replace(p, material="B")], {}) == "sample"
    missing = replace(p, material="A-alt", conditions={"c_rate": None})
    assert miss_reason(gold, [missing], {"A-alt": "A"}) == "condition_missing"
    assert miss_reason(gold, [replace(p, conditions={"c_rate": 2})], {}) == "condition_conflict"
    assert miss_reason(gold, [p], {}) == "competition"
    assert miss_reason(replace(gold, conditions={"c_rate": None}), [p], {}) == "unknown_reference"


def test_grading_separates_misses_from_evidence_and_blocks_unbound_sources():
    row = dict(
        http=200,
        events={"done": 1},
        payload={"citations": [{"paper_id": "X"}]},
        retrieval=[],
        errors=[],
    )
    case = dict(kind="multi", targets=[{"paper_id": "X"}, {"paper_id": "Y"}])
    vote = dict(hits="10", support="1/0", locator="absent")
    answer = grade(row, case, vote)
    assert (answer["grade"], answer["targets"], answer["supported_hits"]) == (0.5, 2, 1)
    with pytest.raises(ValueError, match="binding"):
        grade(row, case, dict(vote, support="1/1"))
    with pytest.raises(ValueError, match="error"):
        grade(dict(row, http=500), case, vote)
    limit = grade(row, dict(kind="limit", targets=[]), dict(hits="1", support="", locator="na"))
    assert limit["grade"] == 1 and limit["targets"] == limit["supported_hits"] == 0


def test_timing_includes_retrieval_and_verification_after_stream():
    events = [
        dict(event="begin", time=10),
        dict(event="reserved", position=1, component="answer_generation_stream"),
        dict(
            event="settled",
            time=23,
            seconds=5,
            position=1,
            finish="stop",
            input=11,
            output=3,
            estimated_cny="0.20",
        ),
        dict(event="complete", count=1, time=31),
    ]
    measured = timing(dict(first=1.5, calls=1, seconds=0.1), events)
    assert measured["seconds"] == 21
    assert measured["first"] == 9.5
    assert summary([measured] * 20 + [dict(measured, seconds=500)])["p95_s"] == 21
    with pytest.raises(ValueError, match="SSE time"):
        timing(dict(first=7, calls=1), events)
