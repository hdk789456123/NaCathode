"""Offline synthetic preparation for v1.3. Inputs are canonical, preassigned records.

No corpus discovery, answer parsing, evidence judgement or production data changes.
"""

from collections import defaultdict
from dataclasses import replace
from math import isclose, isfinite

from backend.infrastructure.eval.v13_e1_diagnostics import known_fields_score
from backend.infrastructure.eval.v13_extraction_scoring import Record, maximum_record_pairs
from backend.infrastructure.eval.v13_stats import Result, Unit


def _known_hit(reference, record):
    """Fixed G2/G3 link. Extras are tracked separately from reference agreement."""
    known = {
        k
        for k, v in reference.conditions.items()
        if v is not None and not (k == "cell_type" and v == "unknown")
    }
    if not known:
        return bool(maximum_record_pairs([reference], [record]))
    conditions = dict(reference.conditions)
    conditions.update({k: record.conditions[k] for k in known})
    return bool(maximum_record_pairs([reference], [replace(record, conditions=conditions)]))


def _index(rows, paper):
    items = list(rows)
    if any(not isinstance(r, Record) or r.paper_id != paper for r in items):
        raise ValueError("invalid record or paper")
    # Use the same validation as full-record scoring, including unmatched rows.
    maximum_record_pairs(items, [])
    return {r.key: r for r in items}


def score_recovery(unit: Unit, gold, before, after, links, *, status="success", error=None):
    """Use one predeclared row-to-reference alignment for G2 and the G3 attempt.

    Material is the frozen canonical entity. Each row is linked once or explicitly
    unassigned. Do not rematch after observing the restored fields.
    """
    refs, old, new = (_index(rows, unit.key) for rows in (gold, before, after))
    if type(unit.references) is not int or len(refs) != unit.references:
        raise ValueError("reference denominator mismatch")
    if status == "failed":
        if new or not isinstance(error, str) or not error.strip():
            raise ValueError("failed recovery needs a reason and no rows")
    elif status != "success" or error is not None or old.keys() != new.keys():
        raise ValueError("unrun, conflicting status or changed recovery rows")
    fields = {frozenset(r.conditions) for group in (refs, old, new) for r in group.values()}
    if len(fields) > 1:
        raise ValueError("inconsistent condition schema")
    if old.keys() != links.keys():
        raise ValueError("missing or unexpected input row or assignment")
    assigned = [key for key in links.values() if key is not None]
    if len(assigned) != len(set(assigned)) or not set(assigned) <= refs.keys():
        raise ValueError("invalid frozen assignments")

    prior = {
        ref for key, ref in links.items() if ref is not None and _known_hit(refs[ref], old[key])
    }
    scores = {"G2": Result(len(prior))}
    if status == "failed":
        scores["G3"] = Result(0, failed=True)
        return scores, dict(
            status=status,
            error=error,
            gained=None,
            lost=None,
            still_incomplete=None,
            added_fields=None,
            known_fields=None,
        )

    current = set()
    added = dict(correct=0, incorrect=0, unknown=0)
    for key, source in old.items():
        restored = new[key]
        if replace(source, conditions=restored.conditions) != restored:
            raise ValueError("changed row identity, entity or measurement")
        target = refs.get(links[key])
        if target is not None:
            if _known_hit(target, restored):
                current.add(target.key)
            # A linked row with the wrong measurement cannot validate individual fields.
            elif not maximum_record_pairs(
                [replace(target, conditions={})], [replace(source, conditions={})]
            ):
                target = None
        for field, initial in source.conditions.items():
            final = restored.conditions[field]
            if initial is not None and initial != final:
                raise ValueError("recovery changed an existing condition")
            if initial is None and final is not None:
                expected = target.conditions.get(field) if target else None
                if expected is None or (field == "cell_type" and expected == "unknown"):
                    added["unknown"] += 1
                else:
                    added["correct" if expected == final else "incorrect"] += 1

    judged = added["correct"] + added["incorrect"]
    scores["G3"] = Result(len(current))
    return scores, dict(
        status=status,
        error=None,
        gained=sorted(current - prior),
        lost=sorted(prior - current),
        known_fields=dict(before=len(prior), after=len(current), references=len(refs)),
        still_incomplete=sorted(refs.keys() - current - prior),
        added_fields=dict(added, precision=added["correct"] / judged if judged else None),
    )


def _group(rows):
    groups = defaultdict(list)
    for row in rows:
        if not isinstance(row, Record) or not isinstance(row.conditions, dict):
            raise ValueError("invalid record")
        groups[row.paper_id].append(row)
    for paper, records in groups.items():
        _index(records, paper)
    return groups


def _scalar(pair):
    return (
        isinstance(pair, tuple)
        and len(pair) == 2
        and type(pair[0]) in (float, int)
        and isfinite(pair[0])
        and isinstance(pair[1], str)
        and bool(pair[1].strip())
    )


def _aligned(refs, rows):
    fields = set().union(*(r.conditions for r in [*refs, *rows]))

    def pad(r):
        return replace(r, conditions={k: r.conditions.get(k) for k in fields})

    return [pad(r) for r in refs], [pad(r) for r in rows]


def score_numeric(
    targets, predictions, *, status="success", error=None, expected=None, actual=None
):
    """Score an explicit list of answer claims, with an optional derived scalar.

    Only requested operands belong in predictions. An invalid or indeterminate
    response scores zero, even when intermediate values happen to match.
    """
    gold = _group(targets)
    if not gold or (expected is not None and not _scalar(expected)):
        raise ValueError("missing numeric targets or invalid derived reference")
    count = sum(map(len, gold.values()))
    rows = list(predictions)
    if status == "failed":
        if rows or actual is not None or not isinstance(error, str) or not error.strip():
            raise ValueError("failure needs a reason and no answer")
    elif status not in {"success", "invalid", "indeterminate"} or error is not None:
        raise ValueError("unrun or conflicting status")

    matched = 0
    if status == "success":
        try:
            claims = _group(rows)
        except (ValueError, TypeError, OverflowError):
            status = "invalid"
        else:
            matched = sum(
                known_fields_score(*_aligned(refs, claims[paper]), paper_id=paper)["hits"]
                for paper, refs in gold.items()
            )
    # Give credit per correctly bound operand. Never treat a correct operand
    # as proof of a requested difference, ratio or other derived answer.
    derived_ok = None
    if expected is not None:
        derived_ok = (
            status == "success"
            and _scalar(actual)
            and actual[1] == expected[1]
            and isclose(actual[0], expected[0], rel_tol=0.01, abs_tol=0.0)
        )
    # Count a requested derived quantity once. A lucky scalar alone earns no credit.
    credit = (matched + int(bool(matched and derived_ok))) / (
        max(count, len(rows)) + int(expected is not None or actual is not None)
    )
    return Result(credit, failed=status == "failed"), dict(
        status=status,
        error=error,
        matched=matched,
        target_credit=credit,
        derived_within_tolerance=derived_ok,
        targets=count,
        partial=0 < credit < 1,
        extra=len(rows) - matched,
    )
