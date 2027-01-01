"""Resolve explicitly declared test attributes for a single PDF quantity."""

import re
from math import isclose

from .grounding import _normalized, measurement_values
from .measurement_checks import _SENTENCE, _scope, retention_basis

_DIRECTION = r"discharg(?:e|ing)|charg(?:e|ing)|reversible"
_CAPACITY = r"(?:specific\s+)?capacit(?:y|ies)\b"
_PAIR = re.compile(rf"\b({_DIRECTION})\s*(?:and|/|-)\s*({_DIRECTION})\s+{_CAPACITY}", re.I)
_LABEL = re.compile(rf"\b({_DIRECTION})\s+{_CAPACITY}|([充放])电(?:比)?容量", re.I)
_SUFFIX = re.compile(rf"\s*(?:for|on|upon|during)\s+(?:the\s+)?(?:first\s+)?({_DIRECTION})\b", re.I)
_CELL = re.compile(r"\b(half|full)[ -]?cells?\b", re.I)
_RECOVERY = re.compile(
    r"\bcapacity\s+recovery\b|\brecovery\s+(?:of\s+capacity|rate)\b|容量恢复率", re.I
)


def _direction(label):
    if label.lower().startswith("charg") or label == "充":
        return "charge"
    return "reversible" if label.lower() == "reversible" else "discharge"


def _capacity_direction(sentence, amounts, i):
    q = amounts[i]
    pair = _PAIR.search(sentence)
    if pair:
        if (
            len(amounts) == 2
            and not _PAIR.search(sentence, pair.end())
            and (pair.end() <= amounts[0].start or pair.start() >= amounts[-1].end)
        ):
            return _direction(pair[1 + i])
        return "ambiguous"
    left = sentence[amounts[i - 1].end if i and not q.shared else 0 : q.start]
    right = sentence[q.end : amounts[i + 1].start if i + 1 < len(amounts) else None]
    labels = list(_LABEL.finditer(left))
    suffix = _SUFFIX.match(right)
    directions = set()
    if labels:
        directions.add(_direction(labels[-1][1] or labels[-1][2]))
    if suffix:
        directions.add(_direction(suffix[1]))
    if len(directions) > 1:
        return "ambiguous"
    return next(iter(directions), None)


def _mass_basis(text):
    if re.search(r"\b(?:whole|full|entire)[ -]cell[ -](?:mass|weight)\b", text, re.I):
        return "whole_cell"
    if re.search(
        r"\b(?:mass|weight)\s+of\s+(?:the\s+)?(?:both\s+)?(?:cathode|anode)"
        r"(?: active materials?)?\s*(?:and|plus|\+|/)\s*(?:the\s+)?(?:anode|cathode)\b"
        r"|\b(?:mass|weight) of both electrodes\b",
        text,
        re.I,
    ):
        return "both_electrodes"
    basis = re.search(
        r"\b(?:mass|weight)\s+of\s+(?:the\s+)?(?:both\s+)?(?:active materials? (?:of|in) )?"
        r"((?:cathode|anode)(?:\s+(?:and|plus)\s+(?:the\s+)?(?:anode|cathode))?)\b"
        r"|\b(cathode|anode)[ -](?:mass|weight)[ -]based\b",
        text,
        re.I,
    )
    if not basis:
        return None
    label = (basis[1] or basis[2]).lower()
    return "both_electrodes" if " " in label else label


def metric_scope(record, source):
    quote = _normalized(record.evidence_quote)
    surrounding, _ = _scope(quote, source)
    result, issues = {}, []
    for text in (surrounding, quote):
        matches = []
        for sentence in _SENTENCE.split(text):
            amounts = measurement_values(sentence, record.property)
            matches.extend(
                (sentence, amounts, i)
                for i, q in enumerate(amounts)
                if isclose(record.value, q.value)
            )
        if len(matches) == 1:
            break
    else:
        return result, issues
    sentence, amounts, i = matches[0]
    # Scope a comparison to the actual clause, not a different cell in the other arm.
    if (
        surrounding
        and re.search(r"\b(?:whereas|while|compared (?:with|to))\b", sentence, re.I)
        and quote != sentence
    ):
        return metric_scope(record, "")
    cells = {x.lower() for x in _CELL.findall(sentence)}
    if len(cells) > 1:
        issues.append("cell_type_ambiguous")
    elif cells and record.cell_type != "unknown" and record.cell_type not in cells:
        issues.append("cell_type_mismatch")
    elif cells and record.cell_type == "unknown" and source and quote in _normalized(source):
        result["cell_type"] = next(iter(cells))
    if record.property == "specific_capacity":
        direction = _capacity_direction(sentence, amounts, i)
        if direction:
            result["capacity_direction"] = direction
        if direction == "charge":
            issues.append("charge_capacity_not_discharge")
        elif direction == "ambiguous":
            issues.append("capacity_direction_ambiguous")
    if record.property == "capacity_retention":
        q = amounts[i]
        left = sentence[amounts[i - 1].end if i else 0 : q.start]
        right = sentence[q.end : amounts[i + 1].start if i + 1 < len(amounts) else None]
        basis = retention_basis(record, left + " " + right)
        if _RECOVERY.search(left) or re.match(r"\s*(?:capacity )?recovery rate\b", right, re.I):
            basis = "rate_recovery"
            issues.append("recovery_not_cycle_retention")
        if basis != "unspecified":
            result["retention_basis"] = basis
    if record.property in ("energy_density", "specific_capacity"):
        basis = _mass_basis(sentence) if len(amounts) == 1 else None
        if basis:
            result["mass_basis"] = basis
            if basis != "cathode":
                issues.append("non_cathode_mass_basis")
        elif record.property == "energy_density" and (
            "full" in cells or record.cell_type == "full"
        ):
            issues.append("unknown_full_cell_mass_basis")
    return result, issues
