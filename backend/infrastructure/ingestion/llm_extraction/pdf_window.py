"""Find independent, continuous PDF evidence for a proposed voltage pair."""

import re
from dataclasses import dataclass
from functools import lru_cache
from math import isclose

from backend.domain.measurement_protocol import protocol_values, sample_state
from backend.infrastructure.graph.condition_backfill import voltage_windows

from .grounding import _normalized, measurement_values
from .measurement_checks import _mentions
from .schemas import ConditionEvidence

WINDOW = ("voltage_low_V", "voltage_high_V")
_AXES = ("current_density_mA_g", "c_rate")
_BOUNDARY = re.compile(r"(?<!\bFig\.)(?<!\bvs\.)(?<=[.!?。;；])\s+", re.I)
_RISK = re.compile(
    r"\b(?:previous\w*|literature|published|reported by|CV|voltammetr\w*|XRD|EIS|GITT|"
    r"impedance|peaks?|plateau|cutoff|respectively|compared|versus|whereas|while|except|"
    r"unless|not|only|different|approximately|about|nearly|storage|synthesi\w*|dried|"
    r"heating|control|instead|other|electrolytes?|either|without|separate\w*|"
    r"second|third|fourth|\d+(?:st|nd|rd|th)|subsequent|afterwards)\b|[<>≈~]|\.\.|…",
    re.I,
)
_GROUP = re.compile(
    r"\belectrochemical performances? of (.+?) (?:electrodes?|cathodes?|samples?) "
    r"(?:was|were) (?:tested|evaluated) (?:in [\w-]+ cells? )?in (?:the |a )?"
    r"voltage (?:range|window|interval) of ",
    re.I,
)
_METHOD = re.compile(
    r"^(?:the )?galvanostatic charge[-/]discharge tests? (?:was|were) "
    r"(?:performed|conducted|carried out) (?:on|using) (?:a |an )?"
    r"(?:battery testing system|tester|battery tester)(?: \([^()]+\))? "
    r"(?:within|in) (?:a |the )?voltage (?:window|range) of ",
    re.I,
)
_FIGURE = re.compile(
    r"^(?:Fig\.|Figure) S?\d+[a-z]? (?:shows?|presents?|displays?) (?:the )?"
    r"cycling performances? of (?:the )?(.+?) electrodes at (?:a current density of )?",
    re.I,
)
_SETTING = re.compile(r"\b(?:full|half)[ -]?(?:cells?|batter(?:y|ies))\b", re.I)
_CURRENT_LIST = re.compile(r"\d\s*(?:,|and|or|to|-)\s*\d+(?:\.\d+)?\s*(?:C|m?A/g)\b")
_DEFINITION = re.compile(r"\s*\(1\s*C\s*=\s*\d+(?:\.\d+)?\s*mAh/g\)\.?$")
_TEST_SYSTEM = re.compile(r"\b([A-Z][A-Z0-9-]{2,})(?: [A-Z0-9-]+)? (?:battery )?test system\b")
_CYCLING_AND_RATE = re.compile(r"\b(?:cycle|cycling)(?: performance)? and rate performance\b", re.I)
_GENERAL_TEST = re.compile(r"\belectrochemical performance\b.*\busing\b", re.I)
_OPERATING_SCOPE = re.compile(
    r"\b(?:cycl\w*|tests?|tested|testing|measure\w*|galvanostatic|charg(?:ed|ing)|discharg\w*|"
    r"performances?|capacit\w*|windows?|operat\w*|evaluat\w*|mAh/g|mA/g)\b",
    re.I,
)


@dataclass(frozen=True)
class WindowMatch:
    kind: str
    proofs: list[tuple[str, ConditionEvidence]]

    @property
    def required_fields(self):
        # A figure is meaningful only together with its test current.
        return self.proofs[0][1].fields


def _clean(text):
    # A soft hyphen can precede the mass unit after a PDF line break.
    return _normalized(re.sub(r"(?<=mA )\xad(?=g)", "", text)).replace("◦", "°")


@lru_cache(maxsize=64)
def _sentences(body):
    """Reuse one paper's page scans across its measurements. Retain exact source text."""
    return tuple((raw, _clean(raw)) for raw in _BOUNDARY.split(body) if raw.strip())


def _group_names(match, names, sample):
    labels = re.split(r",? and |, ", match[1])
    if (
        len(labels) >= 2
        and len(set(labels)) == len(labels)
        and sample in labels
        and set(labels) <= names
    ):
        return set(labels)
    return set()


def _near_result(sentences, i, record, labels):
    quote = _clean(record.evidence_quote)
    if sum(quote in s for _, s in sentences) != 1:
        return False
    for _, text in sentences[i + 1 : i + 3]:
        if _RISK.search(text) or _SETTING.search(text) or re.search(r"\bFig(?:ure)?\.?", text):
            return False
        if any(k in protocol_values(text) for k in (*_AXES, *WINDOW, "temperature_C")):
            return False
        if quote in text:
            return text == quote
        # Only skip a measurement of another member of this exact series.
        subjects = _mentions(text, labels)
        if len(subjects) != 1 or subjects[0][0] == _clean(record.material_mention):
            return False
        if not measurement_values(text, record.property) or sample_state(text):
            return False
    return False


def _repeat(record, text, names, sample, sources):
    subjects = _mentions(text, names)
    if [m[0] for m in subjects] != [sample] or re.search(r"\bcharg(?:e|ing)\b", text, re.I):
        return False
    amounts = measurement_values(text, record.property)
    if (
        len(amounts) != 1
        or subjects[0].end() > amounts[0].start
        or not isclose(amounts[0].value, record.value)
    ):
        return False
    # A subsequent retention experiment must not provide the capacity's current or cycles.
    scope = re.split(
        r"\band (?:improved |high )?(?:cyclability|retention|retain\w*)\b", text, flags=re.I
    )[0]
    if amounts[0].end > len(scope):
        return False
    if len(scope) < len(text) and any(k in protocol_values(text[len(scope) :]) for k in _AXES):
        return False
    if re.search(r"\b(?:initial|first)\b", scope, re.I) and record.cycle_number != 1:
        return False
    values = protocol_values(scope)
    if not any(key in sources and key in values for key in _AXES):
        return False
    return all(
        getattr(record, key) is not None
        and len(opts) == 1
        and isclose(getattr(record, key), next(iter(opts)))
        for key, opts in values.items()
        if key not in WINDOW
    )


def _method_hint(record, page, sentence):
    for proof in record.condition_evidence:
        if proof.page != page or "temperature_C" not in proof.fields:
            continue
        parts = re.split(r"\.{3}|…", _clean(proof.quote))
        if (
            len(parts) == 2
            and min(map(len, parts)) >= 12
            and sentence.startswith(parts[0].strip())
            and sentence.endswith(parts[1].strip())
        ):
            return True
    return False


def _instrument_protocol(pages, bodies, labels, target):
    """Require two distinct sections and a single unambiguous operating window."""
    methods, results = {}, {}
    for page, body in zip(pages, bodies, strict=False):
        for raw, text in _sentences(body):
            if "V" not in text or not _OPERATING_SCOPE.search(text):
                continue
            values = protocol_values(text)
            if not values.get(WINDOW[0]):
                continue
            if any(values[k] != {v} for k, v in zip(WINDOW, target, strict=True)):
                return None
            # A past participle modifying the material is not a synthesis protocol.
            context = re.sub(r"(?<=performance of the )synthesized ", "", text, flags=re.I)
            system = _TEST_SYSTEM.search(text)
            if (
                not system
                or len(raw) > 800
                or _RISK.search(context)
                or sample_state(text)
                or _mentions(text, labels)
                or set(values) != set(WINDOW)
                or not text.endswith(" V.")
                or len(voltage_windows(text)) != 1
                or re.search(r"\b(?:for|but|excluding|selected|subset)\b", text, re.I)
            ):
                continue
            if _CYCLING_AND_RATE.search(text):
                methods[system[1]] = (page, raw)
            elif _GENERAL_TEST.search(text):
                results[system[1]] = (page, raw)
    if len(methods) != 1 or methods.keys() != results.keys():
        return None
    key = next(iter(methods))
    if methods[key][0].index == results[key][0].index:
        return None
    return WindowMatch(
        "instrument_protocol",
        [
            (page.chunk_id, ConditionEvidence(page=page.index, quote=raw, fields=list(WINDOW)))
            for page, raw in (methods[key], results[key])
        ],
    )


def window_evidence(record, pages, bodies, names, sources) -> WindowMatch | None:
    """Return a single supported window. Never use model claims to break a tie."""
    if record.property != "specific_capacity" or record.cell_type == "unknown":
        return None
    if not all(getattr(record, k) is not None for k in WINDOW):
        return None
    sample = _clean(record.material_mention)
    labels = {_clean(n) for n in names} | {sample}
    if (
        not sample
        or sample_state(record.evidence_quote)
        or _RISK.search(record.evidence_quote)
        or re.search(r"\bcharg(?:e|ing)\b", record.evidence_quote, re.I)
    ):
        return None
    hits, methods, groups = [], [], []
    target = (record.voltage_low_V, record.voltage_high_V)
    bodies = tuple(bodies)
    for page, body in zip(pages, bodies, strict=False):
        if any(not m[0].lower().startswith(record.cell_type) for m in _SETTING.finditer(body)):
            return None
        sentences = _sentences(body)
        for i, (raw, text) in enumerate(sentences):
            if "V" not in text or len(raw) > 800 or _RISK.search(text) or sample_state(text):
                continue
            if _CURRENT_LIST.search(text):
                continue
            windows = voltage_windows(text)
            if len(windows) != 1:
                continue
            pair = (windows[0]["low"], windows[0]["high"])
            values = protocol_values(_DEFINITION.sub("", text))
            if any(values.get(k) != {v} for k, v in zip(WINDOW, pair, strict=True)):
                continue
            extra = set(values).difference(WINDOW)
            if (
                pair != target
                and any(values.get(k) == {getattr(record, k)} for k in _AXES)
                and any(m[0] == sample for m in _mentions(text, labels))
            ):
                return None
            if (fig := _FIGURE.match(text)) and (members := _group_names(fig, labels, sample)):
                if page.index != record.evidence_page or not _near_result(
                    sentences, i, record, members
                ):
                    continue
                if len(extra) != 1 or not extra.issubset(_AXES):
                    continue
                axis = next(iter(extra))
                if values[axis] != {getattr(record, axis)}:
                    continue
                if any(
                    p.page == page.index
                    and _clean(p.quote) == text
                    and set((*WINDOW, axis)) <= set(p.fields)
                    for p in record.condition_evidence
                ):
                    hits.append((pair, "figure_series", page, raw, [axis, *WINDOW]))
            elif _repeat(record, text, labels, sample, sources):
                hits.append((pair, "repeated_measurement", page, raw, list(WINDOW)))
            elif (
                (group := _GROUP.search(text))
                and _group_names(group, labels, sample)
                and not extra
                and text.endswith(" V.")
            ):
                groups.append((pair, "shared_method", page, raw, list(WINDOW)))
            elif (
                _METHOD.match(text)
                and extra <= {"temperature_C"}
                and not _mentions(text, labels)
                and not re.search(r"\b(?:for|excluding|but|subset|on samples)\b", text, re.I)
            ):
                methods.append((pair, page, raw, text, values))
    if groups and methods and any(k in sources for k in _AXES):
        if len({m[0] for m in methods + groups}) != 1:
            return None
        hits.extend(groups)
    if not hits and not methods and not groups and any(k in sources for k in _AXES):
        return _instrument_protocol(pages, bodies, labels, target)
    if not hits or {h[0] for h in hits} != {target}:
        return None
    _, kind, page, raw, fields = hits[0]
    proofs = [(page.chunk_id, ConditionEvidence(page=page.index, quote=raw, fields=fields))]
    if kind == "shared_method" and len(methods) == 1:
        _, page, raw, text, values = methods[0]
        if values.get("temperature_C") == {record.temperature_C} and _method_hint(
            record, page.index, text
        ):
            proofs.append(
                (
                    page.chunk_id,
                    ConditionEvidence(page=page.index, quote=raw, fields=["temperature_C"]),
                )
            )
    return WindowMatch(kind, proofs)
