"""Evidence grounding for extracted values.

Production and distillation require the canonical quantity in a located quote
or an exact table row with its own header. Number-only checks are retained for
legacy diagnostics. A pass does not certify sample identity or test conditions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import isclose
from typing import Literal

from backend.infrastructure.ingestion.llm_extraction.normalize import normalize_value
from backend.infrastructure.ingestion.llm_extraction.router import Chunk
from backend.infrastructure.ingestion.llm_extraction.schemas import CANONICAL_UNITS
from backend.infrastructure.ingestion.llm_extraction.unit_markup import rewrite_html_units
from backend.infrastructure.ingestion.numeric_evidence import parse_numeric_evidence
from backend.infrastructure.ingestion.text_normalization import (
    extract_numbers,
    normalize_scientific_text,
)

GroundingStatus = Literal["pass", "partial", "fail"]

QUOTE_THRESHOLD = 0.90
WEAK_QUOTE_THRESHOLD = 0.75
VALUE_TOLERANCE = 0.005
# Fragments shorter than this, left over from splitting an abbreviated quote on "...", are
# too short to be evidence on their own (a unit, a lone number) and are not order-checked.
_MIN_FRAGMENT = 4
# An abbreviated quote must still carry some real text, or two stray words could score 1.0.
_MIN_MATCHED = 12
_SQUASH = re.compile(r"[\s,;:()\[\]{}\"'`]+")
# Inline markup ("mAh g<sup>-1</sup>") carries no meaning for a similarity check and
# the tags survive the glyph cleanup as empty "<sup></sup>" once the ligature is gone.
_MARKUP = re.compile(r"<[^<>]{0,15}>")
# MinerU encodes ligatures from embedded fonts as private-use characters
# (e.g. the "fi" in "specific" survives as U+E103), while a model quoting
# the same sentence writes the Unicode ligature (U+FB01) or plain letters.
# Drop both forms so the same sentence compares equal either way.
_GLYPH_NOISE = re.compile("[\ue000-\uf8ff\ufb00-\ufb06]")


@dataclass(frozen=True)
class GroundingResult:
    status: GroundingStatus
    similarity: float
    value_in_quote: bool
    chunk: Chunk | None


def _squash(text: str) -> str:
    return _SQUASH.sub("", _MARKUP.sub("", _GLYPH_NOISE.sub("", text))).lower()


def _best_window_similarity(needle: str, haystack: str) -> float:
    """Max similarity of ``needle`` against same-length windows of ``haystack``."""
    return _best_window(needle, haystack)[0]


def _best_window(needle: str, haystack: str) -> tuple[float, int]:
    """Best similarity and the offset of the window that produced it."""
    if not needle or not haystack:
        return 0.0, 0
    if len(needle) >= len(haystack):
        return SequenceMatcher(None, needle, haystack, autojunk=False).ratio(), 0
    width = len(needle)
    step = max(1, width // 4)
    best, best_start = 0.0, 0
    for start in range(0, len(haystack) - width + step, step):
        window = haystack[start : start + width]
        ratio = SequenceMatcher(None, needle, window, autojunk=False).ratio()
        if ratio > best:
            best, best_start = ratio, start
            if best == 1.0:
                break
    return best, best_start


_ELLIPSIS = re.compile(r"\.{2,}|…")


def _ellipsis_similarity(needle: str, haystack: str) -> float:
    """Similarity for a quote the model abbreviated with ``...``.

    The prompt asks for a supporting quote, and models routinely elide the parts of a
    sentence they do not need — ``"deliver ... 137.0 ... mAh/g at ... 0.5 ... C"``. Compared
    as one contiguous string that can never clear the threshold, so a correct extraction is
    rejected for being abbreviated. Each surviving fragment must instead be found in the
    text, in order, which still rejects a quote stitched together from unrelated sentences
    (their order would not line up) or one that is mostly invented.

    Fragments shorter than ``_MIN_FRAGMENT`` (units, stray numbers) are ignored for the
    ordering test: they carry no evidence on their own and are covered by the value check.
    Returns 0.0 when the quote has no ellipsis or any fragment fails.
    """
    fragments = [part for part in _ELLIPSIS.split(needle) if len(part) >= _MIN_FRAGMENT]
    if len(fragments) < 2:
        return 0.0
    scores: list[float] = []
    matched = 0
    skipped = 0
    first_start: int | None = None
    last_end = 0
    cursor = 0
    for fragment in fragments:
        direct = haystack.find(fragment, cursor)
        if direct >= 0:
            ratio, start = 1.0, direct
        else:
            ratio, start = _best_window(fragment, haystack)
            if ratio < QUOTE_THRESHOLD or start < cursor:
                return 0.0
        if first_start is None:
            first_start = start
        else:
            skipped += start - last_end
        matched += len(fragment)
        last_end = start + len(fragment)
        cursor = last_end
        scores.append(ratio)
    # Abbreviation may elide a clause, not hop around the article: the text skipped between
    # quoted fragments must stay comparable to the text actually quoted. Without this a
    # handful of common words picked from anywhere in the passage would score 1.0.
    if first_start is None or matched < _MIN_MATCHED or skipped > matched:
        return 0.0
    return sum(scores) / len(scores)


def quote_similarity(quote: str, text: str) -> float:
    needle, haystack = _squash(normalize_scientific_text(quote)), _squash(text)
    if not needle:
        return 0.0
    if needle in haystack:
        return 1.0
    return max(
        _best_window_similarity(needle, haystack),
        _ellipsis_similarity(needle, haystack),
    )


def exact_quote_chunk_ids(quote: str, chunks: list[Chunk]) -> list[str]:
    """Return chunks containing a verbatim normalized quote.

    This locates text only. It deliberately does not check whether the quote supports a
    material/dopant/control claim, and it rejects abbreviated or merely fuzzy matches.
    """
    needle = _squash(normalize_scientific_text(quote))
    if len(needle) < _MIN_MATCHED:
        return []
    return [chunk.chunk_id for chunk in chunks if needle in _squash(chunk.text)]


def _normalized(text: str) -> str:
    # Only repair known word-internal PDF artifacts. A damaged sign is not a minus.
    text = text.replace("⋅", "·")
    # Preserve the phase prime and every subscript. Only join a broken fraction
    # directly between chemical elements, never a fraction in ordinary prose.
    text = re.sub(r"(?<=\b[OP])[’′](?=\d-)", "'", text)
    text = re.sub(r"(\b[A-Z][a-z]?\d+/)\s+(?=\d+[A-Z])", r"\1", text)
    text = re.sub(r"\b(m?A(?: ?h)?)\s*·?\s*g\s*\^\s*[-−]\s*1\b", r"\1/g", text)
    text = re.sub(r"(?<=[a-z])[\ufffe\u00ad](?=[a-z])", "", text)
    text = re.sub(r"\ue103(?=rst\b|rst-|c\b|cant|cien|ed\b|cation|lm\b)", "fi", text)
    text = re.sub(r"\ba\ue09der\b", "after", text)
    text = re.sub(r"\b(D?(?:Na|Li|K)) +\+(?=\s+[a-z]|[,.)]|$)", r"\1+", text)
    text = normalize_scientific_text(rewrite_html_units(text).text, case_sensitive_units=True)
    text = re.sub(r"(?<=\d)\s*[xX×]\s*10\s*\^?\s*([+-])\s*(\d+)(?![\d.])", r"e\1\2", text)
    text = re.sub(r"(?<=\d) +%", "%", text)
    text = re.sub(r" +(?=\)|\.(?: |$))", "", text)
    text = re.sub(r"(?<=\d) *(?=cm2/s\b|mAh/g\b|Ah/g\b)", " ", text)
    text = re.sub(r"[ \t]+(?=[,;:])", "", text)
    text = re.sub(r"(?<=mAh/g),(?=\d)", ", ", text)
    return re.sub(r"(?<![a-zA-Z])(m?Ah)\.g-1\b", r"\1/g", text)


def value_in_text(value: float, text: str, *, tolerance: float = VALUE_TOLERANCE) -> bool:
    """Legacy number lookup. Scale changes require an explicit source unit."""
    normalized = _normalized(text)
    if any(isclose(number, value, rel_tol=tolerance) for number in extract_numbers(normalized)):
        return True
    for quantity in parse_numeric_evidence(normalized):
        if quantity.kind != "scalar":
            continue
        factor = {"Ah/g": 1000, "mV": 0.001, "m2/s": 1e4}.get(quantity.unit)
        if factor and isclose(float(quantity.numbers[0].value) * factor, value, rel_tol=tolerance):
            return True
    return False


_LIST_NUMBER = r"\d+(?:\.\d+)?(?:e[+-]?\d+)?"
_SHARED = re.compile(
    rf"(?P<values>{_LIST_NUMBER}(?:, +{_LIST_NUMBER}){{0,30}}(?:,? and +{_LIST_NUMBER}))"
    r"\s*(?P<unit>m?Ah/g|c?m2/s|%)(?![\w/⁻^+−–·⋅*-]|\.\w)"
)
_CUES = {
    "specific_capacity": (
        r"capacit(?:y|ies)(?: of (?:the )?(?:two|three|four|five|six|seven|eight|nine|ten|\d+)"
        r" (?:samples|electrodes|materials))?"
    ),
    "diffusion_coefficient": r"(?:diffusion coefficients?|DNa\+?)",
    "capacity_retention": r"(?:capacity )?retentions?(?: rates?)?",
    "initial_coulombic_efficiency": r"coulombic efficienc(?:y|ies)",
}
_APPROX = re.compile(
    r"\b(?:close to|nearly|almost|approximately|about|around|roughly|between)\s*$", re.I
)
_SAMPLE_LABEL = r"[A-Z][A-Za-z0-9@/.'+-]{0,72}"
_NAMED_SERIES = re.compile(
    rf"\bcapacities (?:at \d+(?:\.\d+)?\s*(?:C|m?A/g) )?(?:of|for) "
    rf"(?P<names>{_SAMPLE_LABEL}(?:, {_SAMPLE_LABEL}){{0,30}},? and {_SAMPLE_LABEL}) "
    r"(?:were|are) $"
)


@dataclass(frozen=True)
class Scalar:
    value: float
    start: int
    end: int
    shared: bool = False
    sample_order: tuple[str, ...] = ()


def measurement_values(text: str, prop: str) -> list[Scalar]:
    """Canonical scalars in source order. A shared unit requires the whole list."""
    found = []
    covered = set()
    cue = _CUES.get(prop)
    if cue:
        for group in _SHARED.finditer(text):
            before = text[: group.start()]
            order = ()
            if prop == "specific_capacity" and (named := _NAMED_SERIES.search(before)):
                names = tuple(re.split(r",? and |, ", named["names"]))
                tail = text[group.end() :]
                if len(names) == len(set(names)) == len(
                    re.findall(_LIST_NUMBER, group["values"])
                ) and re.match(r",? respectively(?:[.;]|$)", tail):
                    order = names
            capacity_suffix = (
                prop == "specific_capacity"
                and re.search(r"\b(?:were|are) +$", before, re.I)
                and re.match(
                    r" +for (?:the )?(?:(?:first|initial|discharge|specific) +)*capacit(?:y|ies)\b",
                    text[group.end() :],
                    re.I,
                )
            )
            if (
                not order
                and not capacity_suffix
                and not re.search(rf"\b{cue}\s+(?:of|was|were|is|are)\s+$", before, re.I)
            ):
                continue
            if re.match(r"\s*(?:±|\+ */ *-|to\b|[-~–])", text[group.end() :]):
                continue
            for item in re.finditer(_LIST_NUMBER, group["values"]):
                number, unit = normalize_value(prop, float(item[0]), group["unit"])
                if unit == CANONICAL_UNITS[prop]:
                    pos = group.start() + item.start()
                    found.append(Scalar(number, pos, group.end(), True, order))
                    covered.add(pos)
    for q in parse_numeric_evidence(text):
        if q.kind != "scalar" or q.start in covered or _APPROX.search(text[: q.start]):
            continue
        number, unit = normalize_value(prop, float(q.numbers[0].value), q.unit)
        if unit == CANONICAL_UNITS[prop]:
            found.append(Scalar(number, q.start, q.end))
    return sorted(found, key=lambda q: q.start)


def _supports(value: float, prop: str, text: str, start: int = 0, end: int | None = None) -> bool:
    """Require a complete quantity within the quote's offsets in the full source."""
    stop = len(text) if end is None else end
    return any(
        start <= q.start and q.end <= stop and isclose(value, q.value)
        for q in measurement_values(text, prop)
    )


def _table_support(value: float, prop: str, quote: str, text: str) -> bool:
    """Use a unitless cell only with its own column header and an exact row."""
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("|")]
    if len(lines) < 3 or quote.strip() not in lines[2:]:
        return False
    headers = lines[0].strip("|").split("|")
    cells = quote.strip().strip("|").split("|")
    if len(headers) != len(cells):
        return False
    for header, cell in zip(headers, cells, strict=True):
        if not re.fullmatch(r"\s*[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\s*", cell):
            continue
        units = re.findall(r"(?<!\w)(?:m?Ah/g|m?V|Wh/kg|mWh/g|c?m2/s|%)(?!\w)", header)
        if len(units) == 1 and _supports(value, prop, f"{cell.strip()} {units[0]}"):
            return True
    return False


def ground_value(
    value: float,
    evidence_quote: str,
    chunks: list[Chunk],
    *,
    property_name: str | None = None,
) -> GroundingResult:
    """Check the quoted span, keeping unverified fuzzy matches for review."""
    best_chunk: Chunk | None = None
    best_similarity = 0.0
    quote = _normalized(evidence_quote)
    typed = property_name is not None
    in_quote = (
        _supports(value, property_name, quote) if property_name else value_in_text(value, quote)
    )
    in_source = False
    for chunk in chunks:
        source = _normalized(chunk.text)
        exact = bool(quote) and (evidence_quote in chunk.text or quote in source)
        similarity = 1.0 if exact else quote_similarity(evidence_quote, chunk.text)
        if similarity < best_similarity:
            continue
        if property_name and exact:
            if chunk.modality == "table" and _table_support(value, property_name, quote, source):
                return GroundingResult("pass", 1.0, True, chunk)
            if in_quote and any(
                _supports(value, property_name, source, match.start(), match.end())
                for match in re.finditer(re.escape(quote), source)
            ):
                return GroundingResult("pass", 1.0, True, chunk)
        if similarity > best_similarity:
            best_similarity, best_chunk = similarity, chunk
            in_source = value_in_text(value, source)
        if not typed and similarity == 1.0:
            break
    if not typed and best_similarity >= QUOTE_THRESHOLD and in_quote and in_source:
        status: GroundingStatus = "pass"
    elif (
        best_similarity >= QUOTE_THRESHOLD
        and in_source
        or best_similarity >= WEAK_QUOTE_THRESHOLD
        and in_quote
        and in_source
    ):
        status = "partial"
    else:
        status = "fail"
    return GroundingResult(
        status=status,
        similarity=round(best_similarity, 4),
        value_in_quote=in_quote,
        chunk=best_chunk if best_similarity >= WEAK_QUOTE_THRESHOLD else None,
    )
