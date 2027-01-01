from dataclasses import replace

import pytest

from backend.infrastructure.eval.v13_e1_diagnostics import compare, known_fields_score
from backend.infrastructure.eval.v13_extraction_scoring import Record

GROUP = dict(paper_id="P", canonical="M", aliases=["P2-M (x = 0)"], source="p2 table")
G = Record(
    "g",
    "M",
    "capacity",
    100,
    "mAh/g",
    {"cell_type": "unknown", "rate": 0, "voltage": None},
    paper_id="P",
)


def run(preds, refs=(G,), **kw):
    return compare(refs, preds, paper_id="P", **kw)["matched"]


def test_alias_only_within_scope():
    p = replace(G, material="P2–M(x=0)")
    assert not run([p])
    assert run([p], groups=[GROUP])
    for name in ("P2-M(x=1)", "O3-M(x=0)", "M aged", "M@coat", "m"):
        assert not run([replace(p, material=name)], groups=[GROUP])
    with pytest.raises(ValueError, match="outside"):
        run([p], groups=[dict(GROUP, paper_id="other")])
    with pytest.raises(ValueError, match="ambiguous"):
        run([p], groups=[GROUP, dict(GROUP, canonical="other")])


def test_specific_unknown_fields_only_and_no_mutation():
    p = replace(G, conditions=dict(G.conditions, cell_type="half", voltage=4))
    assert not run([p])
    assert not run([p], ignore_extra=["cell_type"])
    assert not run([p], ignore_extra=["voltage"])
    assert run([p], ignore_extra=G.conditions)[0]["fields"] == dict(
        cell_type="extra", voltage="extra", rate="agree"
    )
    assert p.conditions["voltage"] == 4 and G.conditions["voltage"] is None
    for v in (None, 1):
        assert not run(
            [replace(p, conditions=dict(p.conditions, rate=v))], ignore_extra=G.conditions
        )


def test_no_known_conditions_and_omissions():
    g = replace(G, conditions=dict(G.conditions, rate=None))
    assert not run([G], refs=[g], ignore_extra=G.conditions)
    with pytest.raises(ValueError, match="schema"):
        run([replace(G, conditions={})], ignore_extra=G.conditions)
    with pytest.raises(ValueError, match="outside"):
        run([replace(G, paper_id="Q")])
    with pytest.raises(ValueError, match="invalid condition"):
        run([replace(G, conditions=dict(G.conditions, voltage=True))], ignore_extra=G.conditions)


def test_rematch_uses_unique_predictions_and_prefers_strict():
    first = replace(G, key="1", conditions=dict(G.conditions, voltage=4))
    second = replace(G, key="2", value=99.1)
    other = replace(first, key="other", value=100.9)
    assert len(run([first, second], refs=[G, other], ignore_extra=["voltage"])) == 2
    assert run([first, second], ignore_extra=["voltage"])[0]["prediction"] == "2"
    assert len(run([first], refs=[G, other], ignore_extra=["voltage"])) == 1


def test_basic_diagnostics_keep_original_fields_and_separate_unknowns():
    g = replace(G, conditions=dict(G.conditions, cycle=8, other=None))
    p = replace(g, conditions=dict(g.conditions, rate=1, cycle=None, voltage=3))
    result = compare([g], [p], paper_id="P", ignore_extra=g.conditions)
    assert not result["matched"]
    assert result["basic"][0]["fields"] == dict(
        rate="conflict",
        cycle="missing",
        cell_type="both_unknown",
        voltage="extra",
        other="both_unknown",
    )


def test_empty_and_out_of_tolerance():
    assert compare([], [], paper_id="P") == {"matched": [], "basic": []}
    assert not run([replace(G, value=102)], ignore_extra=G.conditions)
    assert not run([replace(G, unit="Wh/kg")], ignore_extra=G.conditions)
    assert not run([replace(G, property="other")], ignore_extra=G.conditions)


def test_supplement_preserves_unknown_exact_records_and_counts_extras_once():
    g2 = replace(G, key="g2", value=70, conditions=dict(G.conditions, rate=None))
    p = replace(G, material="P2–M(x=0)", conditions=dict(G.conditions, voltage=4))
    report = known_fields_score(
        [G, g2], [p, replace(p, key="copy"), g2], paper_id="P", groups=[GROUP], invalid_count=1
    )
    assert report["hits"] == 2 and report["f1"] == pytest.approx(4 / 6)
    assert [extra["field"] for extra in report["unjudged_fields"]] == ["voltage"]
    for pred in (replace(g2, conditions=dict(g2.conditions, voltage=4)), replace(G, value=70)):
        assert known_fields_score([g2], [pred], paper_id="P")["hits"] == 0
    for rate in (None, 1):
        wrong = replace(G, conditions=dict(G.conditions, rate=rate, voltage=4))
        assert known_fields_score([G], [wrong], paper_id="P")["hits"] == 0
