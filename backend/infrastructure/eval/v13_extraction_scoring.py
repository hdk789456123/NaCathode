"""Independent complete-record matching preparation for v1.3 E1 scoring.

This module is deliberately separate from the historical extraction evaluator.
It matches whole records only when identity, value, unit and every declared
condition agree. It never edits predictions or fills omitted fields.
"""

import math
from dataclasses import dataclass, field

import networkx as nx


@dataclass(frozen=True)
class Record:
    key: str
    material: str
    property: str
    value: float
    unit: str
    conditions: dict[str, float | int | str | None]

    paper_id: str = field(kw_only=True)


def _valid_number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _validate(row):
    for token in (row.key, row.paper_id, row.material, row.property, row.unit):
        if not isinstance(token, str) or not token.strip():
            raise ValueError("expected nonempty canonical identity")
    if not _valid_number(row.value):
        raise ValueError("invalid value")
    for key, value in row.conditions.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("invalid condition key")
        if (
            value is not None
            and not _valid_number(value)
            and not (isinstance(value, str) and value.strip())
        ):
            raise ValueError("invalid condition")


def _value_ok(expected, actual, tolerance):
    if expected == actual:
        return True
    if expected == 0 or actual == 0:
        return False
    return abs(expected - actual) / max(abs(expected), abs(actual)) <= tolerance


def _edge(g, p, tolerance):
    if (g.material, g.property, g.unit) != (p.material, p.property, p.unit):
        return None
    if not _value_ok(float(g.value), float(p.value), tolerance):
        return None
    if g.conditions != p.conditions:
        return None
    return abs(float(g.value) - float(p.value)) / max(abs(float(g.value)), abs(float(p.value)), 1.0)


def maximum_record_pairs(gold, predictions, *, value_tolerance=0.01):
    if not _valid_number(value_tolerance) or value_tolerance < 0:
        raise ValueError("invalid tolerance")
    papers = set()
    for rows in (gold, predictions):
        for row in rows:
            _validate(row)
            papers.add(row.paper_id)
        keys = [r.key for r in rows]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate record key")
    if len(papers) > 1:
        raise ValueError("expected a single paper")
    graph = nx.Graph()
    for i, _g in enumerate(gold):
        graph.add_node(("g", i), bipartite=0)
    for j, _p in enumerate(predictions):
        graph.add_node(("p", j), bipartite=1)
    for i, g in enumerate(gold):
        for j, p in enumerate(predictions):
            error = _edge(g, p, value_tolerance)
            if error is not None:
                graph.add_edge(("g", i), ("p", j), weight=-error)
    matched = nx.algorithms.matching.max_weight_matching(graph, maxcardinality=True)
    pairs = []
    for left, right in matched:
        if left[0] == "p":
            left, right = right, left
        pairs.append((gold[left[1]], predictions[right[1]]))
    return sorted(pairs, key=lambda pair: (pair[0].key, pair[1].key))


def complete_record_score(gold, predictions, *, value_tolerance=0.01):
    pairs = maximum_record_pairs(gold, predictions, value_tolerance=value_tolerance)
    tp = len(pairs)
    fp = len(predictions) - tp
    fn = len(gold) - tp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    denominator = 2 * tp + fp + fn
    f1 = 2 * tp / denominator if denominator else None
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)
