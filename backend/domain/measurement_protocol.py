"""Explicit experimental qualifiers shared by extraction, retrieval and review."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict

_AGED = re.compile(r"\b(?:air[- ]?)?(?:aged|age?ing)\b|老化(?:后|的|样品)?", re.I)
_FRESH = re.compile(
    r"\b(?:fresh|as[- ]prepared|unaged|non[- ]aged|before (?:air )?age?ing)\b|新鲜|未老化|老化前",
    re.I,
)
_OTHER = re.compile(r"\b(?:fresh|aged)\s+(?:electrolyte|solvent|solution|water|separator)\b", re.I)


def sample_state(text: str) -> str | None:
    """A mixed or negated statement cannot identify the state of a single value."""
    text = _OTHER.sub("", text)
    fresh = _FRESH.search(text)
    aged = _AGED.search(_FRESH.sub("", text))
    if re.search(r"\b(?:not|never|no|without)\s+(?:air[- ])?(?:fresh|aged|age?ing)\b", text, re.I):
        return "ambiguous"
    if fresh and aged:
        return "ambiguous"
    return "fresh" if fresh else "aged" if aged else None


_NUM = r"\d+(?:\.\d+)?"
_UNIT_END = r"(?![A-Za-z0-9_/])"
_CONDITIONS = re.compile(
    rf"(?<![A-Za-z0-9.+\-])(?:"
    rf"(?P<low>{_NUM})\s*(?:V\s*)?(?:[-~–—−]|to|and|至|到)\s*(?P<high>{_NUM})\s*V{_UNIT_END}|"
    rf"(?P<temperature_C>-?{_NUM})\s*°\s*C{_UNIT_END}|"
    rf"(?P<density>{_NUM})\s*(?P<amp>m?A)\s*(?:/\s*g|g\s*\^?[-−]1){_UNIT_END}|"
    rf"(?P<c_rate>{_NUM})\s*C{_UNIT_END}|C\s*/\s*(?P<divisor>{_NUM}){_UNIT_END}|"
    r"(?P<cycle_number>\d+)\s*(?:cycles?\b|次循环|圈|次(?=后|时|的|[，。？,?\s]|$)))"
)


def protocol_values(text: str) -> dict[str, set[float]]:
    """Collect alternatives rather than combining different protocols into one."""
    result = defaultdict(set)
    for m in _CONDITIONS.finditer(unicodedata.normalize("NFKC", text)):
        if m["low"]:
            result["voltage_low_V"].add(float(m["low"]))
            result["voltage_high_V"].add(float(m["high"]))
        elif m["density"]:
            result["current_density_mA_g"].add(
                float(m["density"]) * (1000 if m["amp"] == "A" else 1)
            )
        elif m["divisor"]:
            divisor = float(m["divisor"])
            if divisor > 0 and math.isfinite(divisor):
                result["c_rate"].add(1 / divisor)
        else:
            result[m.lastgroup].add(float(m[m.lastgroup]))
    return dict(result)
