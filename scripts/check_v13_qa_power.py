"""Synthetic planning sensitivity for the two-sided Q6-Q4 strict accuracy test.

No benchmark inputs. Exchangeability is assumed within each simulated null.
The first Holm threshold bounds rejection conservatively, the last optimistically.
"""

import hashlib
import json
import math
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import binom

TRIALS = 20_000
SEED = 20261224


@lru_cache(maxsize=2048)
def _tails(weights):
    """Exact tail of |sum of signed cluster scores|, grouped by absolute magnitude."""
    probabilities = np.array([1.0])
    for magnitude, count in enumerate(weights, 1):
        if not count:
            continue
        step = np.zeros(2 * count * magnitude + 1)
        step[:: 2 * magnitude] = binom.pmf(np.arange(count + 1), count, 0.5)
        probabilities = np.convolve(probabilities, step)
    center = len(probabilities) // 2
    tails = 2 * np.cumsum(probabilities[center:][::-1])[::-1]
    tails[0] = 1.0
    return tails


def scenario(*, clusters, size, rho, discordance, delta, seed, trials=TRIALS):
    """Each paper shares one draw with probability rho, otherwise draws independently."""
    if not (0 <= abs(delta) <= discordance <= 1 and 0 <= rho <= 1):
        raise ValueError("invalid discordance, difference or correlation")
    if any(type(x) is not int or x <= 0 for x in (clusters, size, trials)):
        raise ValueError("positive counts required")
    rng = np.random.default_rng(seed)
    p_values = []
    observed = 0
    for start in range(0, trials, 500):
        n = min(500, trials - start)
        draws = rng.random((n, clusters, size))
        if size > 1:
            common = rng.random((n, clusters, 1)) < rho
            draws = np.where(common, draws[:, :, :1], draws)
        differences = np.where(
            draws < (discordance + delta) / 2, 1, np.where(draws < discordance, -1, 0)
        )
        observed += int(differences.sum())
        scores = differences.sum(axis=2)
        magnitudes = np.abs(scores)
        counts = np.stack([(magnitudes == i).sum(axis=1) for i in range(1, size + 1)], axis=1)
        for hist, total in zip(counts.tolist(), abs(scores.sum(axis=1)), strict=True):
            p_values.append(_tails(tuple(hist))[total])
    p = np.asarray(p_values)
    return dict(
        clusters=clusters,
        per_cluster=size,
        questions=clusters * size,
        rho=rho,
        discordance=discordance,
        delta=delta,
        seed=seed,
        trials=trials,
        realized_difference=observed / (trials * clusters * size),
        power_at_first_holm_threshold=float(np.mean(p <= 0.05 / 3)),
        power_at_unadjusted_threshold=float(np.mean(p <= 0.05)),
    )


def main():
    examples = []
    for n in (100, 200, 400, 600):
        for discordance in (0.2, 0.3, 0.4):
            for size, rho in ((1, 0.0), (2, 0.5)):
                examples.append(
                    scenario(
                        clusters=n // size,
                        size=size,
                        rho=rho,
                        discordance=discordance,
                        delta=0.1,
                        seed=SEED + len(examples),
                    )
                )
    output = (
        Path(__file__).resolve().parents[1]
        / "outputs/eval/v1.3/Q-power"
        / datetime.now().strftime("synthetic-%Y%m%d-%H%M%S-%f")
    )
    output.mkdir(parents=True, exist_ok=False)
    data = dict(
        protocol="v1.3",
        comparison="Q6-Q4",
        scope="synthetic sensitivity only, no pilot scores or sample size approval",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        test="exact two-sided sign exchange by paper, bounds for Holm family of three",
        max_mc_standard_error=0.5 / math.sqrt(TRIALS),
        external_calls=0,
        fee_cny=0,
        scenarios=examples,
    )
    with (output / "report.json").open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
    print(output)
    for r in examples:
        print(
            r["questions"],
            r["discordance"],
            r["per_cluster"],
            round(r["power_at_first_holm_threshold"], 4),
            round(r["power_at_unadjusted_threshold"], 4),
        )


if __name__ == "__main__":
    main()
