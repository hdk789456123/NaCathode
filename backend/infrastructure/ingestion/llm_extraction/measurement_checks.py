"""Check sample, operating condition and metric assignments for PDF observations."""

from __future__ import annotations

import re
from math import isclose

from backend.domain.measurement_protocol import protocol_values

from .grounding import _normalized, measurement_values
from .pdf_binding import has_protocol_series, ordered_protocol

_SENTENCE = re.compile(r"(?<!\bFig\.)(?<!\bFigs\.)(?<!\bEq\.)(?<=[.!?。;；])\s+")
_COMPARISON = re.compile(r"\s+(?:while|whereas|compared (?:to|with))\s+", re.I)
_VARIANT = re.compile(r"(?:\bx\s*=|\bwt\s*%|@|\b(?:coated|uncoated)\b)", re.I)
_RATE = re.compile(r"(?<![\w.+-])(\d+(?:\.\d+)?)\s*C\b")
_LABELS = {
    "energy_retention": r"\benergy(?: density)?\s+(?:retention|retained)|能量保持|能量保留",
    "capacity_retention": r"\bcapacit(?:y|ies)\s+retentions?|容量保持|容量保留",
    "initial_coulombic_efficiency": r"\bcoulombic efficienc(?:y|ies)|\bICE\b|库仑效率",
}


def _percent_metric(text, start, end):
    """Use labels near this percentage, not an unrelated metric in the same quote."""
    left = re.split(r"[%；;。]|\.\s+", text[:start])[-1]
    right = re.split(r"[%；;。,]|\.\s+|\s+(?:and|but|while)\s+", text[end:])[0]
    suffix = re.match(
        r"\s*(?:of\s+)?(?:(?:its|the|initial|original|discharge|specific)\s+)*"
        r"(energy|capacity|coulombic efficiency|能量|容量|库仑效率)\b",
        right,
        re.I,
    )
    if suffix:
        name = suffix[1].lower()
        if name in ("energy", "能量"):
            return "energy_retention"
        if name in ("capacity", "容量"):
            return "capacity_retention"
        return "initial_coulombic_efficiency"
    labels = [
        (m.end(), key) for key, pattern in _LABELS.items() for m in re.finditer(pattern, left, re.I)
    ]
    if labels:
        return max(labels)[1]
    if re.search(r"\bretention\b", left + " " + right, re.I):
        return "capacity_retention"
    return None


def _mentions(text, names):
    labels = sorted({n for n in names if n}, key=lambda n: (-len(n), n))
    if not labels:
        return []
    pattern = r"(?<![\w@/+-])(?:" + "|".join(map(re.escape, labels)) + r")(?![\w@/+-]|\.\d)"
    return list(re.finditer(pattern, text))


def measurement_sentence(record, names):
    """Do not treat other sentences in a multi-sentence quote as local conditions."""
    text = _normalized(record.evidence_quote)
    if not _SENTENCE.search(text):
        return record
    positions = [
        s
        for s in _SENTENCE.split(text)
        for q in measurement_values(s, record.property)
        if isclose(q.value, record.value)
    ]
    if len(positions) != 1:
        return record
    material = _normalized(record.material_mention)
    labels = _mentions(positions[0], {_normalized(n) for n in names} | {material})
    if not any(m[0] == material for m in labels):
        return record
    return record.model_copy(update={"evidence_quote": positions[0]})


def comparison_clause(record, names):
    """Scope both assignment and condition validation to the same quoted clause."""
    text = _normalized(record.evidence_quote)
    if not _COMPARISON.search(text) or _SENTENCE.search(text):
        return record, []
    clauses = _COMPARISON.split(text)
    values = [measurement_values(clause, record.property) for clause in clauses]
    if sum(bool(group) for group in values) < 2:
        return record, []
    matches = [
        clause
        for clause, group in zip(clauses, values, strict=True)
        for q in group
        if isclose(q.value, record.value)
    ]
    if len(matches) != 1:
        return record, ["comparison_quantity_unresolved"]
    clause = matches[0].strip().rstrip(",")
    material = _normalized(record.material_mention)
    labels = _mentions(clause, {_normalized(n) for n in names} | {material})
    if not any(m[0] == material for m in labels):
        return record, ["comparison_sample_unresolved"]
    return record.model_copy(update={"evidence_quote": clause}), []


def _scope(quote, source):
    """Only use contiguous same-page context at an unambiguous source position."""
    if not source or not quote:
        return "", ""
    text = _normalized(source)
    if text.count(quote) != 1 or _SENTENCE.search(quote):
        return "", ""
    prefix, _, suffix = text.partition(quote)
    prior = _SENTENCE.split(prefix)
    tail = "" if quote.endswith((".", "!", "?", "。")) else _SENTENCE.split(suffix)[0]
    sentence = prior[-1] + quote + tail
    if len(sentence) > 800:
        return "", ""
    return sentence, prior[-2] if len(prior) > 1 else ""


def _verified_retention_order(previous, sentence, percentages, names):
    """Link adjacent lists only if every printed ratio confirms the same ordering."""
    if not (
        re.search(r"\binitial\b", previous, re.I)
        and re.search(r"\bretained capacities\b", sentence, re.I)
        and "respectively" in previous.lower()
        and "respectively" in sentence.lower()
    ):
        return []
    labels = [m[0] for m in _mentions(previous, names)]
    initial = measurement_values(previous, "specific_capacity")
    retained = measurement_values(sentence, "specific_capacity")
    if not (len(labels) == len(set(labels)) == len(initial) == len(retained) == len(percentages)):
        return []
    if any(
        a.value <= 0 or abs(100 * b.value / a.value - pct.value) > 0.005
        for a, b, pct in zip(initial, retained, percentages, strict=True)
    ):
        return []
    return labels


def _coating_matches(material, names, sentence):
    pattern = r"\bx\s*=\s*(\d+(?:\.\d+)?)\s*wt%"
    variant = re.search(pattern, material)
    if not variant or re.findall(r"(\d+(?:\.\d+)?)\s*wt%", sentence) != [variant[1]]:
        return False
    candidates = {n for n in names if (m := re.search(pattern, n)) and m[1] == variant[1]}
    return candidates == {material} and not _mentions(sentence, names - candidates)


def _parameter_order(previous, sentence, quantities, material):
    """Match a unique composition series on the same page, preserving all subscripts."""
    target = re.fullmatch(r"([xyzδ])\s*=\s*(\d+(?:\.\d+)?)", material)
    if (
        not target
        or "respectively" not in sentence.lower()
        or not all(q.shared for q in quantities)
    ):
        return []
    number = r"\d+(?:\.\d+)?"
    lists = re.findall(rf"\(\s*{target[1]}\s*=\s*({number}(?:,\s*{number})+)\s*\)", previous)
    if len(lists) != 1 or re.search(r"\b(?:reverse|reversed|decreasing order)\b", sentence, re.I):
        return []
    values = [v.strip() for v in lists[0].split(",")]
    if len(set(map(float, values))) != len(values) or len(values) != len(quantities):
        return []
    return [f"{target[1]}={v}" for v in values]


def retention_basis(record, text):
    if record.property != "capacity_retention":
        return None
    if "cycle_number" in protocol_values(text):
        return "cycling"
    if re.search(r"\b(?:air[- ]exposed|exposure|aged)\b", text, re.I):
        return "exposure"
    if re.search(r"\b(?:current density reaches|rate performance|rate capability)\b", text, re.I):
        return "rate"
    return "unspecified"


_INITIAL_CAPACITY = re.compile(
    r"\b(?:initial|first)(?:[- ]cycle)?\s+(?:(?:discharge|charging|charge)\s+)?(?:specific\s+)?capacity\b",
    re.I,
)
_RETENTION = re.compile(r"\b(?:capacity\s+retention|retained|retaining)\b", re.I)


def _condition_scope(text, record):
    """Separate the initial capacity from a later retention test in the same sentence."""
    if record.property != "specific_capacity":
        return text
    initial = _INITIAL_CAPACITY.search(text)
    if not initial:
        return text
    quantities = measurement_values(text, record.property)
    if len(quantities) != 1 or initial.end() > quantities[0].start:
        return text
    if not isclose(quantities[0].value, record.value):
        return text
    retention = _RETENTION.search(text, quantities[0].end)
    return text[: retention.start()] if retention else text


def measurement_conditions(text, record):
    scope = _condition_scope(text, record)
    values = protocol_values(scope)
    if scope != text:
        values.setdefault("cycle_number", {1})
    return values


def assignment_checks(record, sample_names, source="", *, pdf_v3=False, binding_detail=None):
    """Return review reasons and the strength of the literal sample link."""
    quote = _normalized(record.evidence_quote)
    material = _normalized(record.material_mention)
    names = {_normalized(n) for n in sample_names} | {material}
    quantities = measurement_values(quote, record.property)
    positions = [i for i, q in enumerate(quantities) if isclose(q.value, record.value)]
    if not positions:
        # A header-qualified table cell can lack a literal unit in the row.
        return (["missing_quantity"] if record.modality != "table" else []), "unresolved"
    if len(positions) > 1:
        return ["repeated_value"], "unresolved"
    i = positions[0]
    q = quantities[i]
    issues = []
    scope, previous = _scope(quote, source)
    if record.unit == "%":
        metric = _percent_metric(quote, q.start, q.end)
        if scope:
            start = scope.index(quote)
            surrounding = _percent_metric(scope, start + q.start, start + q.end)
            if not surrounding and re.search(
                r"\b(?:specific energy|energy density)\b", scope, re.I
            ):
                surrounding = "energy_retention"
            metric = metric or surrounding
        if metric and metric != record.property:
            issues.append("metric_mismatch")
    if record.cycle_number and retention_basis(record, quote) == "rate":
        issues.append("rate_not_cycling")
    before = _SENTENCE.split(quote[: q.start])[-1]
    after = _SENTENCE.split(quote[q.start :])[0]
    sentence = before + after
    # Rebase offsets after excluding other sentences, including figure labels.
    if sentence != quote:
        quantities = measurement_values(sentence, record.property)
        indices = [j for j, v in enumerate(quantities) if isclose(v.value, record.value)]
        if len(indices) != 1:
            return [*issues, "sentence_quantity_unresolved"], "unresolved"
        i = indices[0]
        q = quantities[i]
    conditions = measurement_conditions(sentence, record) if pdf_v3 else protocol_values(sentence)
    matches = _mentions(sentence, names)
    axis = None
    if pdf_v3:
        axis = ordered_protocol(record, sentence, quantities, i, matches)
        if axis:
            conditions[axis["field"]] = {axis["value"]}
            if binding_detail is not None:
                binding_detail["protocol_position"] = axis
        elif record.property == "specific_capacity" and has_protocol_series(sentence, quantities):
            issues.append("protocol_order_unresolved")
    fields = conditions if pdf_v3 and sentence == quote else protocol_values(quote)
    if axis:
        fields[axis["field"]] = {axis["value"]}
    for field in fields:
        supplied = getattr(record, field, None)
        if supplied is not None and not any(
            isclose(supplied, v) for v in conditions.get(field, ())
        ):
            issues.append(field + "_mismatch")
    rates = list(_RATE.finditer(_condition_scope(sentence, record) if pdf_v3 else sentence))
    if not axis and len(rates) > 1 and record.c_rate is not None:
        paired = all(
            v.end <= m.start() and (j + 1 == len(quantities) or m.end() <= quantities[j + 1].start)
            for j, (m, v) in enumerate(zip(rates, quantities, strict=False))
        )
        if (
            len(rates) != len(quantities)
            or ("respectively" not in sentence.lower() and not paired)
            or not isclose(float(rates[i][1]), record.c_rate)
        ):
            issues.append("rate_order_unresolved")
    if re.search(r"\b\d+\s*days?\s*(?:,|and)\s*\d+\s*days?\b", sentence, re.I):
        issues.append("multiple_exposure_times")

    in_quote = bool(matches)
    if not matches and scope and len(quantities) == 1:
        if pdf_v3 and _COMPARISON.search(scope):
            # A truncated quote may omit the control label. Do not borrow a
            # subject across the clause boundary.
            clauses = [part for part in _COMPARISON.split(scope) if quote in part]
            scope = clauses[0] if len(clauses) == 1 else ""
            if not _mentions(scope, names):
                issues.append("comparison_sample_unresolved")
        contextual = _mentions(scope, names)
        if len(contextual) == 1:
            matches = contextual
    labels = [m[0] for m in matches]
    if q.sample_order and tuple(labels) != q.sample_order:
        issues.append("sample_order_unresolved")
    state = "unresolved"
    # Position checks use the same coordinate system as the quoted quantities.
    local = (
        [
            m
            for m in matches
            if m.end() <= q.start
            and re.fullmatch(r"\s*\([^()]*", sentence[m.end() : q.start])
            and ")" in sentence[q.end :]
        ]
        if in_quote
        else []
    )
    if not material:
        issues.append("missing_sample")
    elif labels and material not in labels:
        issues.append("other_sample")
    elif axis:
        if getattr(record, axis["field"]) is None:
            issues.append("missing_ordered_protocol")
        else:
            state = "ordered_protocol"
    elif len(local) == 1:
        if local[0][0] != material:
            issues.append("sample_order_mismatch")
        else:
            state = "parenthetical"
    elif len(labels) > 1:
        if re.search(r"\b(?:compared (?:with|to)|in contrast to|reverse order)\b", sentence, re.I):
            issues.append("sample_order_unresolved")
        elif len(labels) != len(quantities) or len(set(labels)) != len(labels):
            issues.append("sample_count_mismatch")
        elif all(m.end() <= quantities[0].start for m in matches) or all(
            m.start() >= quantities[-1].end for m in matches
        ):
            if labels[i] != material:
                issues.append("sample_order_mismatch")
            else:
                state = "ordered"
        elif all(
            m.end() <= v.start and (j == 0 or quantities[j - 1].end <= m.start())
            for j, (m, v) in enumerate(zip(matches, quantities, strict=True))
        ) or (
            len(labels) == 2
            and matches[0].end() <= quantities[0].start
            and matches[1].start() >= quantities[1].end
            and re.search(r"\bversus\b", sentence[quantities[0].end : quantities[1].start], re.I)
            and sentence[quantities[1].end : matches[1].start()].strip() == "for"
        ):
            if labels[i] != material:
                issues.append("sample_order_mismatch")
            else:
                state = "paired"
        else:
            issues.append("sample_order_unresolved")
    elif not labels:
        prior = (
            _verified_retention_order(previous, scope, quantities, names)
            if record.property == "capacity_retention"
            else []
        )
        series = _parameter_order(previous, scope, quantities, material)
        if series and series[i] == re.sub(r"\s+", "", material):
            state = "parameter_order"
        elif prior and prior[i] == material:
            state = "adjacent_ratios"
        elif _coating_matches(material, names, scope):
            state = "coating_fraction"
        elif _VARIANT.search(material) or len(quantities) > 1:
            issues.append("sample_not_located")
    elif len(quantities) > 1 and q.shared and len(rates) != len(quantities):
        issues.append("shared_unit_assignment_unresolved")
    else:
        state = "literal"
    return issues, state
