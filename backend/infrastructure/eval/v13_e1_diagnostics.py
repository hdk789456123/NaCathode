"""Known-field scoring for v1.3. Historical sensitivity analyses use compare directly."""

import re
import unicodedata
from dataclasses import replace

import networkx as nx

from backend.infrastructure.eval.v13_extraction_scoring import maximum_record_pairs


def _label(label):
    if not isinstance(label, str) or not label.strip():
        raise ValueError("empty sample label")
    text = unicodedata.normalize("NFKC", label)
    return re.sub("[‐‑‒–—−]", "-", "".join(text.split()))


def sample_index(groups, paper_id):
    """Only accept explicit, source-located, paper-local equivalences."""
    index = {}
    for group in groups:
        if group["paper_id"] != paper_id:
            raise ValueError("alias outside paper")
        _label(group["source"])
        canonical = _label(group["canonical"])
        for name in [canonical, *group["aliases"]]:
            token = _label(name)
            if index.setdefault(token, canonical) != canonical:
                raise ValueError("ambiguous sample alias")
    return index


def _unknown(key, value):
    return value is None or (key == "cell_type" and value == "unknown")


def _state(key, expected, actual):
    if _unknown(key, expected):
        return "both_unknown" if _unknown(key, actual) else "extra"
    if _unknown(key, actual):
        return "missing"
    return "agree" if expected == actual else "conflict"


def compare(gold, predictions, *, paper_id, groups=(), ignore_extra=(), keep_exact=False):
    """Compare one paper. 'extra' is not a verified fact, even on a selected edge.

    Baseline and alias-only modes require identical condition dictionaries. A
    sensitivity mode can ignore predictions on specified unknown reference
    fields. It still requires every known reference value, including zero.
    """
    index = sample_index(groups, paper_id)
    ignore = set(ignore_extra)
    rows = [*gold, *predictions]
    if any(r.paper_id != paper_id for r in rows):
        raise ValueError("record outside paper")
    keys = set(rows[0].conditions) if rows else set()
    if any(set(r.conditions) != keys for r in rows) or not ignore <= keys:
        raise ValueError("inconsistent condition schema")

    def canonical(r):
        label = _label(r.material)
        return replace(r, material=index.get(label, label))

    refs, preds = [canonical(r) for r in gold], [canonical(r) for r in predictions]
    ref_index = {r.key: r for r in refs}
    pred_index = {r.key: r for r in preds}
    strict = maximum_record_pairs(refs, preds)
    base = maximum_record_pairs(
        [replace(r, conditions={}) for r in refs],
        [replace(r, conditions={}) for r in preds],
    )
    if not ignore:
        pairs = strict
    else:
        graph = nx.Graph()
        for i, g in enumerate(refs):
            unknown_only = all(_unknown(f, v) for f, v in g.conditions.items())
            if unknown_only and not keep_exact:
                continue
            for j, p in enumerate(preds):
                if (g.material, g.property, g.unit) != (p.material, p.property, p.unit):
                    continue
                extra = {f for f in ignore if _unknown(f, g.conditions[f])}
                if unknown_only and g.conditions != p.conditions:
                    continue
                masked = dict(p.conditions)
                for f in extra:
                    masked[f] = g.conditions[f]
                if maximum_record_pairs([g], [replace(p, conditions=masked)]):
                    # At equal cardinality, prefer exact conditions over extra assertions.
                    graph.add_edge(("g", i), ("p", j), weight=int(g.conditions == p.conditions))
        pairs = []
        for a, b in nx.max_weight_matching(graph, maxcardinality=True):
            if a[0] == "p":
                a, b = b, a
            pairs.append((refs[a[1]], preds[b[1]]))

    def describe(g, p):
        return dict(
            reference=g.key,
            prediction=p.key,
            fields={f: _state(f, g.conditions[f], p.conditions[f]) for f in sorted(keys)},
        )

    return {
        "matched": [describe(g, p) for g, p in sorted(pairs, key=lambda x: x[0].key)],
        "basic": [describe(ref_index[g.key], pred_index[p.key]) for g, p in base],
    }


def known_fields_score(gold, predictions, *, paper_id, groups=(), invalid_count=0):
    """Primary F1. Preserve strict hits even when every condition is unknown."""
    if type(invalid_count) is not int or invalid_count < 0:
        raise ValueError("invalid rejected row count")
    refs, preds = list(gold), list(predictions)
    sample = next(iter(refs or preds), None)
    matches = compare(
        refs,
        preds,
        paper_id=paper_id,
        groups=groups,
        ignore_extra=() if sample is None else sample.conditions,
        keep_exact=True,
    )["matched"]
    extras = [
        dict(reference=m["reference"], prediction=m["prediction"], field=field)
        for m in matches
        for field, state in m["fields"].items()
        if state == "extra"
    ]
    n = len(preds) + invalid_count
    total = len(refs) + n
    return dict(
        hits=len(matches),
        references=len(refs),
        predictions=n,
        f1=2 * len(matches) / total if total else None,
        unjudged_fields=extras,
    )
