"""Validate the order of a PDF capacity series and its test conditions."""

from __future__ import annotations

import re
from math import isfinite

from backend.domain.measurement_protocol import protocol_values

from .grounding import _normalized

_NUMBER = r"\d+(?:\.\d+)?"
_UNIT = r"(?:m?A/g|C)"
_TERM = rf"{_NUMBER}(?:\s*{_UNIT})?"
_FIGURE = r"\s+\((?:Fig\.|Figure)\s+S?\d+(?:[a-z]|\([a-z]\))?\)"
# The complete list must follow the capacity unit. Never match a suffix of a
# longer list, a range, or a list belonging to a different experiment.
_AXIS = re.compile(
    rf"\s+at\s+(?:(?:current densities|rates) of\s+)?"
    rf"(?P<items>{_TERM}(?:,\s+{_TERM}){{0,30}},?\s+and\s+{_NUMBER}\s*{_UNIT})"
    rf"(?:{_FIGURE})?,?\s+respectively[.,]?\s*$"
)
_TERM_PARTS = re.compile(rf"({_NUMBER})\s*({_UNIT})?")
_ORDER_RISK = re.compile(
    r"\b(?:reverse\w*|descending|ascending|opposite|approximately|about|nearly|between)\b|[≈~<>]",
    re.I,
)


# Detect malformed lists more broadly than _AXIS accepts. Otherwise an invalid
# first item can make a trailing shared unit look like a single common current.
_SERIES_START = re.compile(r"\s+at\s+", re.I)
_LIST_PAIR = re.compile(
    rf"{_TERM}(?:,\s*(?:and\s+)?|\s+(?:and|to|or)\s+|\s*[-–~]\s*)"
    rf"(?:(?:about|approximately|nearly)\s+)?[+\-−≈<>~]?\s*{_NUMBER}"
)
_AXIS_UNIT = re.compile(rf"\d\s*{_UNIT}\b")
_EXPLICIT_CAPACITIES = re.compile(
    rf"{_NUMBER}\s*m?Ah/g(?:,\s+{_NUMBER}\s*m?Ah/g){{0,30}},?\s+and\s+{_NUMBER}\s*m?Ah/g"
)


def has_protocol_series(sentence, quantities):
    if len(quantities) < 2:
        return False
    tail = sentence[quantities[-1].end :]
    return bool(_SERIES_START.match(tail) and _AXIS_UNIT.search(tail) and _LIST_PAIR.search(tail))


def ordered_protocol(record, sentence, quantities, position, labels):
    """Return a one-based, auditable association only for a unique printed pairing."""
    if record.property != "specific_capacity" or len(quantities) < 2:
        return None
    last = quantities[-1].end
    axis = _AXIS.fullmatch(sentence[last:])
    if axis is None or _ORDER_RISK.search(sentence):
        return None
    if len(labels) != 1 or labels[0][0] != _normalized(record.material_mention):
        return None
    if labels[0].end() > quantities[0].start:
        return None
    if {"current_density_mA_g", "c_rate"}.intersection(protocol_values(sentence[:last])):
        return None
    shared = all(q.shared and q.end == last for q in quantities)
    if not shared and not _EXPLICIT_CAPACITIES.fullmatch(sentence[quantities[0].start : last]):
        return None
    parts = _TERM_PARTS.findall(axis["items"])
    if len(parts) != len(quantities):
        return None
    unit = parts[-1][1]
    if not unit or any(u != unit for _, u in parts[:-1] if u):
        return None
    if any(u for _, u in parts[:-1]) and not all(u for _, u in parts):
        return None
    values = [float(number) * (1000 if unit == "A/g" else 1) for number, _ in parts]
    if len(set(values)) != len(values) or any(not isfinite(x) or x <= 0 for x in values):
        return None
    field = "c_rate" if unit == "C" else "current_density_mA_g"
    return dict(field=field, index=position + 1, count=len(values), value=values[position])
