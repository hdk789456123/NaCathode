"""Synthetic regressions for the data-only diagnostics."""

import json

from scripts.audit_bailian_sft import diagnostics


def test_presence_only_uses_excerpt_and_distinguishes_reused_excerpts():
    def example(prop, unit, excerpt, present):
        m = [dict(c_rate=1, cycle_number=None)] if present else []
        return json.dumps(
            {
                "messages": [
                    {},
                    dict(content=f"Property: {prop} ({unit})\nExcerpt:\n{excerpt}"),
                    dict(content=json.dumps(dict(measurements=m))),
                ]
            }
        )

    text = "X delivered 100 mAh/g."
    rows = [
        example("specific_capacity", "mAh/g", text, True),
        example("capacity_retention", "%", text, False),
        example("capacity_retention", "%", "Y had a first-cycle efficiency of 88%.", False),
    ]
    result = diagnostics("\n".join(rows))
    assert result["reused"] == 1 and result["excerpts"] == 2
    assert result["with_both_conditions"] == 0
    assert result["two_property_presence_only"] == {
        "true_positive": 1,
        "true_negative": 1,
        "false_positive": 1,
    }
