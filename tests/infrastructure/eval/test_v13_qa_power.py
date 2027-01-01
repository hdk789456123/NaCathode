"""Synthetic checks for the question-level planning model."""

from itertools import product

import pytest
from scipy.stats import binom

from scripts.check_v13_qa_power import _tails, scenario


@pytest.mark.parametrize("weights", [(), (0,), (5,), (2, 3), (3, 2, 1), (0, 2, 1)])
def test_exact_distribution_matches_enumeration(weights):
    values = [i for i, k in enumerate(weights, 1) for _ in range(k)]
    exhaustive = [
        abs(sum(v * s for v, s in zip(values, signs, strict=True)))
        for signs in product((-1, 1), repeat=len(values))
    ]
    for threshold, p in enumerate(_tails(weights)):
        assert p == pytest.approx(sum(x >= threshold for x in exhaustive) / len(exhaustive))


def test_simulation_matches_exact_one_way_binomial_power():
    # With only positive discordances the first Holm cutoff requires at least 7.
    args = dict(clusters=60, rho=1, discordance=0.1, delta=0.1, seed=12, trials=10000)
    for size in (1, 2):
        result = scenario(size=size, **args)
        assert result["power_at_first_holm_threshold"] == pytest.approx(
            binom.sf(6, 60, 0.1), abs=0.02
        )
        assert result["power_at_unadjusted_threshold"] == pytest.approx(
            binom.sf(5, 60, 0.1), abs=0.02
        )


def test_null_and_impossible_scenarios():
    args = dict(clusters=10, size=2, rho=0.25, discordance=0, seed=42, trials=500)
    assert scenario(delta=0, **args)["power_at_unadjusted_threshold"] == 0
    with pytest.raises(ValueError):
        scenario(delta=0.1, **args)
