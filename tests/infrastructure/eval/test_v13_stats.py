"""Synthetic protocol checks only. No corpus, model, or test-pool access."""

import pytest

from backend.infrastructure.eval.v13_stats import Result, Unit, compare, holm_primary


def test_questions_share_transitive_sources_and_keep_timeouts():
    units = [Unit(k, tuple(k)) for k in ["a", "bc", "ab", "c", "d"]]
    runs = {
        "Q6": {u.key: Result(1) for u in units},
        "Q4": {u.key: Result(0, failed=u.key == "ab") for u in units},
    }
    report = compare("Q", units, runs, seed=5)
    assert report["clusters"] == 2
    assert report["permutations"] == 4 and report["p"] == 0.5
    assert report["failures"] == [0, 1]
    assert report["paired"] == dict(q6_higher=5, q4_higher=0, tied=0)
    assert report["ci95"] == [1, 1]
    del runs["Q4"]["ab"]
    with pytest.raises(ValueError, match="unrun"):
        compare("Q", units, runs, seed=5)


def test_micro_f1_recomputes_both_denominators_instead_of_averaging_papers():
    units = [Unit("a", ("a",), 9), Unit("b", ("b",))]
    runs = {
        "E1-PDF": {"a": Result(9, 10), "b": Result(0, failed=True)},
        "E1-MD": {"a": Result(0, 1), "b": Result(1, 1)},
    }
    r = compare("E", units, runs, seed=7)
    assert r["totals"] == [[18, 20], [2, 12]]
    assert r["difference"] == pytest.approx(0.9 - 2 / 12)
    assert r["ci95"] == pytest.approx([-1, 18 / 19])
    assert r["bootstrap_draws"] == 10_000
    assert r["p"] == 1


def test_graph_keeps_regressions_and_reports_undefined_draws():
    units = [Unit("x", ("source",), 10), Unit("y", ("other",), 0)]
    runs = {"G3": {"x": Result(3), "y": Result(0)}, "G2": {"x": Result(5), "y": Result(0)}}
    r = compare("G", units, runs, seed=1)
    assert r["difference"] == pytest.approx(-0.2)
    assert r["undefined_bootstrap"] > 0 and r["ci95"] is None
    assert r["p"] == 1
    empty = compare("G", [], {"G2": {}, "G3": {}}, seed=1)
    assert empty["difference"] is empty["p"] is empty["ci95"] is None


def test_monte_carlo_seed_and_plus_one_correction():
    units = [Unit(str(i), (str(i),)) for i in range(16)]
    runs = {a: {u.key: Result(hit) for u in units} for a, hit in [("Q6", 1), ("Q4", 0)]}
    r = compare("Q", units, runs, seed=9)
    assert r == compare("Q", units, runs, seed=9)
    assert not r["exact"] and r["permutations"] == 10_000
    assert 1 / 10001 <= r["p"] < 0.01


def test_three_way_holm_with_missing_result_and_monotonicity():
    assert holm_primary({"E": 0.01, "G": None, "Q": 0.04}) == {"E": 0.03, "G": None, "Q": 0.08}
    assert holm_primary({"E": 0.01, "G": 0.011, "Q": 0.015}) == dict.fromkeys("EGQ", 0.03)
    with pytest.raises(ValueError):
        holm_primary({"Q": 0.02})


@pytest.mark.parametrize("result", [Result(2), Result(1, failed=True), Result(-1), Result(0, 1)])
def test_reject_invalid_question_scores(result):
    with pytest.raises(ValueError):
        compare("Q", [Unit("a", ("a",))], {"Q6": {"a": result}, "Q4": {"a": Result(0)}}, seed=1)


def test_reject_duplicate_papers_and_legacy_arms():
    units = [Unit("x", ("a",)), Unit("y", ("a",))]
    data = {"x": Result(0), "y": Result(0)}
    with pytest.raises(ValueError, match="duplicate paper"):
        compare("G", units, {"G2": data, "G3": data}, seed=1)
    with pytest.raises(ValueError, match="arm"):
        compare("Q", units, {"S3": data, "Q6": data}, seed=1)


def test_fractional_inference():
    units = [Unit("a", ("x",)), Unit("b", ("y",))]
    runs = {"Q6": {"a": Result(0.75), "b": Result(0.5)}, "Q4": {"a": Result(0.25), "b": Result(0)}}
    result = compare("Q", units, runs, seed=12)
    assert result["difference"] == 0.5
    assert result["ci95"] == [0.5, 0.5]
    assert result["paired"] == dict(q6_higher=2, q4_higher=0, tied=0)
