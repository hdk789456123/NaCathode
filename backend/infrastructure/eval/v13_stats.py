"""Paired primary comparisons for v1.3. Only accepts already scored, aligned units."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np

ARMS = {"E": ("E1-PDF", "E1-MD"), "G": ("G3", "G2"), "Q": ("Q6", "Q4")}
DRAWS = 10_000


@dataclass(frozen=True)
class Unit:
    """One frozen paper (E/G) or numeric question (Q), with canonical source IDs."""

    key: str
    sources: tuple[str, ...]
    references: int = 1


@dataclass(frozen=True)
class Result:
    """No entry means unrun. Explicit failed runs have zero hits and predictions."""

    hits: int | float
    predictions: int = 0  # E only, including false positives
    failed: bool = False


def _components(units):
    # A multi-paper item joins all questions sharing any of its sources transitively.
    parent = list(range(len(units)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owners = {}
    for i, unit in enumerate(units):
        for source in unit.sources:
            parent[root(i)] = root(owners.setdefault(source, i))
    groups = {}
    for i in range(len(units)):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def _counts(task, unit, result):
    n, h, p = unit.references, result.hits, result.predictions
    if any(type(x) is not int or x < 0 for x in (n, p)):
        raise ValueError("invalid counts")
    if type(h) not in ((int, float) if task == "Q" else (int,)) or not 0 <= h <= n:
        raise ValueError("invalid counts")
    if type(result.failed) is not bool or (result.failed and (h or p)):
        raise ValueError("failed run with a prediction")
    if task == "E":
        if p < h:
            raise ValueError("hits exceed predictions")
        return 2 * h, n + p
    if p or (task == "Q" and n != 1):
        raise ValueError("expected matches per reference or one question")
    return h, n


def _difference(totals):
    scores = np.full(totals.shape[:-1], np.nan)
    den = totals[..., 1]
    np.divide(totals[..., 0], den, out=scores, where=den > 0)
    return scores[..., 0] - scores[..., 1]


def _inference(clusters, observed, seed):
    size = len(clusters)
    bootstrap, swap = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    # Sum raw numerators and denominators in each draw, including each sampled copy.
    diffs = []
    for _ in range(DRAWS // 100):
        picks = bootstrap.integers(size, size=(100, size))
        diffs.extend(_difference(clusters[picks].sum(axis=1)))
    invalid = int(np.isnan(diffs).sum())
    # Avoid conditioning an interval on a selected subset of defined draws.
    interval = None if invalid else np.quantile(diffs, [0.025, 0.975]).tolist()

    exact = size <= 13
    draws = 2**size if exact else DRAWS
    extreme = undefined = 0
    for start in range(0, draws, 100):
        stop = min(start + 100, draws)
        if exact:
            mask = (np.arange(start, stop)[:, None] >> np.arange(size)) & 1
        else:
            mask = swap.integers(2, size=(stop - start, size))
        swapped = np.where(mask[:, :, None, None], clusters[:, ::-1], clusters)
        delta = _difference(swapped.sum(axis=1))
        undefined += int(np.isnan(delta).sum())
        extreme += int((np.abs(delta) >= abs(observed) - 1e-14).sum())
    correction = int(not exact)
    return dict(
        seed=seed,
        ci95=interval,
        bootstrap_draws=DRAWS,
        undefined_bootstrap=invalid,
        exact=exact,
        permutations=draws,
        undefined_permutations=undefined,
        p=None if undefined else (extreme + correction) / (draws + correction),
    )


def compare(
    task: str,
    units: Sequence[Unit],
    runs: Mapping[str, Mapping[str, Result]],
    *,
    seed: int,
):
    """Require both named arms and the complete frozen roster. Never drop failures."""
    names = ARMS[task]
    keys = [u.key for u in units]
    if len(set(keys)) != len(keys) or any(not k.strip() for k in keys):
        raise ValueError("duplicate or missing item ID")
    if set(runs) != set(names) or any(set(runs[a]) != set(keys) for a in names):
        raise ValueError("unrun or unexpected item/arm")
    for u in units:
        if (
            not isinstance(u.sources, tuple)
            or not u.sources
            or any(not s.strip() for s in u.sources)
        ):
            raise ValueError("missing canonical sources")
    groups = _components(units)
    if task != "Q" and len(groups) != len(units):
        raise ValueError("duplicate paper source")
    raw = np.array(
        [[_counts(task, u, runs[a][u.key]) for a in names] for u in units],
        dtype=float if task == "Q" else np.int64,
    ).reshape(-1, 2, 2)
    totals = raw.sum(axis=0)
    difference = float(_difference(totals))
    report = dict(
        arms=list(names),
        items=len(keys),
        clusters=len(groups),
        references=sum(u.references for u in units),
        totals=totals.tolist(),
        failures=[sum(x.failed for x in runs[a].values()) for a in names],
        difference=difference if isfinite(difference) else None,
        p=None,
        ci95=None,
    )
    if task == "Q":
        a, b = raw[:, :, 0].T
        report["paired"] = dict(
            q6_higher=int((a > b).sum()),
            q4_higher=int((b > a).sum()),
            tied=int((a == b).sum()),
        )
    if len(groups) >= 2 and isfinite(difference):
        clusters = np.stack([raw[g].sum(axis=0) for g in groups])
        report.update(_inference(clusters, difference, seed))
    return report


def holm_primary(p_values: Mapping[str, float | None]):
    """Family size stays three even when a primary result is undefined."""
    if set(p_values) != set(ARMS):
        raise ValueError("supply all three comparisons, using None for undefined")
    adjusted = dict.fromkeys(ARMS)
    previous = 0.0
    valid = []
    for name, p in p_values.items():
        if p is not None:
            if isinstance(p, bool) or not isfinite(p) or not 0 <= p <= 1:
                raise ValueError("invalid p-value")
            valid.append((p, name))
    for rank, (p, name) in enumerate(sorted(valid)):
        previous = max(previous, min(1.0, p * (len(ARMS) - rank)))
        adjusted[name] = previous
    return adjusted
