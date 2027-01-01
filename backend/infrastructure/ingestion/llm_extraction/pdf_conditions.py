"""Check PDF condition claims without promoting a model's page references to facts."""

import re
from math import isclose

from backend.domain.measurement_protocol import protocol_values, sample_state

from .grounding import _normalized, measurement_values
from .measurement_checks import _SENTENCE, _mentions, _scope, measurement_conditions
from .pdf_window import WINDOW, window_evidence
from .schemas import CONDITION_FIELDS, ConditionEvidence

_UNSAFE = re.compile(
    r"\b(?:synthesi\w*|calcined|sintered|annealed|dried|heated|storage|stored|"
    r"previous\w*|literature|except\w*|unless|respectively|compared|whereas|"
    r"approximately|about|not|only if|impedance|EIS|GITT|CV|voltammetry)\b|[<>≈~]",
    re.I,
)
_TEST = re.compile(r"\b(?:test\w*|cycl\w*|galvanostatic|measur\w*|discharg\w*|evaluat\w*)\b", re.I)
_CELL = re.compile(r"\b(half|full)[ -]?cells?\b", re.I)
_BIBLIOGRAPHY = re.compile(
    r"\b(?:references|bibliography)\s*(?:\(\s*1\s*\)|\[\s*1\s*\]|1\.\s+[A-Z])", re.I
)
_ALL = re.compile(
    r"\b(?:all|each|every)\s+(?:(?:the|assembled|electrochemical)\s+)*(?:(?:half|full)[ -]?)?(?:cells?|tests?|measurements?|evaluations?|samples?)\b",
    re.I,
)
_METHOD = re.compile(
    r"^(?:the\s+)?(?:galvanostatic tests? of the assembled cells|electrochemical cycling|"
    r"charge[-/]discharge tests?)\s+(?:was|were)\s+(?:performed|conducted|carried out)\b",
    re.I,
)
_RESTRICTED = re.compile(
    r"\b(?:for|except|only|excluding|while|but|however|different|various|control|selected|"
    r"subset|specifically|on samples?|on electrodes?)\b",
    re.I,
)
_LIST = re.compile(r"\d\s*(?:,|and|or|to|-)\s*[-+]?\d+(?:\.\d+)?\s*(?:°\s*C|C|m?A/g)\b")


def _values(text, record=None):
    text = text.replace("◦", "°")
    if record is None:
        return protocol_values(text)
    values = measurement_conditions(text, record)
    if record.property in {"specific_capacity", "initial_coulombic_efficiency"} and re.search(
        r"\b(?:initial|first)(?:\s+\w+){0,2}\s+(?:discharge|cycle|capacity)\b", text, re.I
    ):
        values.setdefault("cycle_number", set()).add(1)
    return values


def _source(proof, pages, children):
    """Require an unabridged, uniquely located scope. Check the enclosing sentence too."""
    quote = _normalized(proof.quote)
    if len(quote) < 12 or re.search(r"\.{2,}|…", quote):
        return None
    for page in pages:
        heading = _BIBLIOGRAPHY.search(page.text)
        if heading and (
            page.index < proof.page
            or (page.index == proof.page and quote not in _normalized(page.text[: heading.start()]))
        ):
            return None
    for group in (pages, children):
        matches = []
        for chunk in group:
            if chunk.index != proof.page or chunk.modality != "text":
                continue
            text = _normalized(chunk.text)
            if text.count(quote) != 1:
                continue
            sentence, _ = _scope(quote, chunk.text)
            if sentence:
                matches.append((chunk, sentence))
        if len(matches) == 1:
            return matches[0]
        if matches:
            break
    return None


def _body_pages(pages):
    """Stop at an explicit numbered bibliography, not a mention of reference samples."""
    for page in pages:
        heading = _BIBLIOGRAPHY.search(page.text)
        if heading:
            yield page.text[: heading.start()]
            break
        yield page.text


def _in_scope(record, sentence, names, pages=()):
    if _UNSAFE.search(sentence) or _LIST.search(sentence) or not _TEST.search(sentence):
        return False
    kinds = {m[1].lower() for m in _CELL.finditer(sentence)}
    observed = {m[1].lower() for m in _CELL.finditer(record.evidence_quote)}
    if (kinds | observed) - {record.cell_type}:
        return False
    if not kinds and any(
        m[1].lower() != record.cell_type
        for text in _body_pages(pages)
        for m in _CELL.finditer(text)
    ):
        return False
    if (
        sample_state(sentence) != sample_state(record.evidence_quote)
        or sample_state(sentence) == "ambiguous"
    ):
        return False
    sample = _normalized(record.material_mention)
    labels = {m[0] for m in _mentions(sentence, {_normalized(n) for n in names} | {sample})}
    if labels:
        return labels == {sample}
    if _RESTRICTED.search(sentence):
        return False
    if _ALL.search(sentence):
        return True
    return bool(
        record.cell_type != "unknown"
        and record.property
        in {"specific_capacity", "capacity_retention", "initial_coulombic_efficiency"}
        and _METHOD.search(sentence)
    )


_FIGURE_PROTOCOL = re.compile(
    r"^(?:Furthermore, |Moreover, )?(?:Fig\.|Figure) S?\d+[a-z]? "
    r"(?:illustrates|shows|presents) the (?:long-cycle|cycling|rate) performance(?:s)? of "
    r"(.+?) at \d+(?:\.\d+)?\s*(?:C|m?A/g)\.$",
    re.I,
)


def _figure_protocol(record, pages, names, sentence):
    """A figure header in this exact PDF quote can supply one shared current."""
    parts = _SENTENCE.split(record.evidence_quote)
    if len(parts) != 2 or _normalized(parts[1]) != sentence:
        return None
    header = _normalized(parts[0])
    match = _FIGURE_PROTOCOL.fullmatch(header)
    if not match or _UNSAFE.search(header) or sample_state(sentence) or _CELL.search(sentence):
        return None
    labels = re.split(r",? and |, ", match[1])
    sample = _normalized(record.material_mention)
    known = {_normalized(n) for n in names} | {sample}
    if sample not in labels or len(set(labels)) != len(labels) or not set(labels) <= known:
        return None
    if [m[0] for m in _mentions(sentence, known)] != [sample]:
        return None
    axes = {"current_density_mA_g", "c_rate"}
    if axes.intersection(protocol_values(sentence)):
        return None
    values = protocol_values(header)
    if len(values) != 1 or not axes.intersection(values):
        return None
    field = next(iter(values))
    if values[field] != {getattr(record, field)}:
        return None
    for page, body in zip(pages, _body_pages(pages), strict=False):
        if (
            page.index == record.evidence_page
            and _normalized(body).count(_normalized(record.evidence_quote)) == 1
        ):
            return (
                field,
                ConditionEvidence(page=page.index, quote=parts[0], fields=[field]),
                page.chunk_id,
            )
    return None


def corroborate_sample(record, pages, names):
    """Require the same exact initial discharge value and current in a named restatement."""
    from .pdf_window import _RISK, _SETTING, _sentences

    quote = _normalized(record.evidence_quote)
    initial = re.compile(
        r"\b(?:initial|first(?:[- ]cycle)?) discharge (?:specific )?capacity\b", re.I
    )
    if (
        record.property != "specific_capacity"
        or record.modality != "text"
        or record.cell_type == "unknown"
        or record.cycle_number != 1
        or not initial.search(quote)
        or _RISK.search(quote)
        or sample_state(quote)
        or len(measurement_values(quote, record.property)) != 1
    ):
        return None
    sample = _normalized(record.material_mention)
    known = {_normalized(n) for n in names} | {sample}
    axes = set(protocol_values(quote)).intersection({"current_density_mA_g", "c_rate"})
    if len(axes) != 1:
        return None
    axis = axes.pop()
    if protocol_values(quote)[axis] != {getattr(record, axis)}:
        return None
    witness = None
    for page, body in zip(pages, _body_pages(pages), strict=False):
        if any(not m[0].lower().startswith(record.cell_type) for m in _SETTING.finditer(body)):
            return None
        for raw, text in _sentences(body):
            if (
                not initial.search(text)
                or len(raw) > 800
                or _RISK.search(text)
                or sample_state(text)
            ):
                continue
            values = protocol_values(text)
            if values.get(axis) != {getattr(record, axis)}:
                continue
            amounts = measurement_values(text, record.property)
            if not any(isclose(q.value, record.value) for q in amounts):
                continue
            labels = _mentions(text, known)
            if not labels:
                continue
            if (
                len(amounts) != 1
                or [m[0] for m in labels] != [sample]
                or labels[0].end() > amounts[0].start
            ):
                return None
            if any(v != {getattr(record, k)} for k, v in values.items()):
                return None
            witness = dict(page=page.index, quote=raw, chunk_id=page.chunk_id, field=axis)
    return witness


def check_conditions(record, pages, children, names, binding, recovered, *, binding_detail):
    """Keep independently supported values. Preserve rejected proposals in the audit."""
    located = record.grounding_status == "pass" and not record.plausibility
    sentence_scope = binding_detail.get("measurement_sentence", record.evidence_quote)
    scope = binding_detail.get("comparison_clause", sentence_scope)
    local = _values(_normalized(scope), record) if located else {}
    if located and (axis := binding_detail.get("protocol_position")):
        local[axis["field"]] = {axis["value"]}
    sources, missing, evidence = {}, {}, []
    candidates = {}
    conflicts = set()
    for proof in record.condition_evidence:
        found = _source(proof, pages, children)
        if not located or not found or binding == "unresolved":
            continue
        chunk, sentence = found
        if not _in_scope(record, sentence, names, pages):
            continue
        printed = _values(_normalized(proof.quote))
        surrounding = _values(sentence)
        if any(len(v) != 1 for v in surrounding.values()):
            continue
        mismatches = {
            key
            for key, values in surrounding.items()
            if getattr(record, key) is not None
            and not isclose(getattr(record, key), next(iter(values)))
        }
        if mismatches:
            # A contradictory proof must not disappear before comparison with another
            # proof for the same field. A different test rate cannot supply its window.
            conflicts.update(mismatches.intersection(proof.fields))
            continue
        for field in proof.fields:
            if printed.get(field) and printed[field] == surrounding.get(field):
                (value,) = printed[field]
                candidates.setdefault(field, []).append((value, proof, chunk.chunk_id))

    header = None
    if located and binding == "literal" and "measurement_sentence" in binding_detail:
        header = _figure_protocol(record, pages, names, sentence_scope)
        if header:
            key, proof, chunk_id = header
            candidates.setdefault(key, []).append((getattr(record, key), proof, chunk_id))
    for field in CONDITION_FIELDS:
        value = getattr(record, field)
        if value is None:
            continue
        if located and field in recovered:
            sources[field] = recovered[field]
            continue
        values = local.get(field, set())
        if values:
            # assignment_checks already validates the position in an ordered C-rate list.
            if (len(values) == 1 or field == "c_rate") and any(isclose(value, v) for v in values):
                sources[field] = dict(page=record.evidence_page, quote=record.evidence_quote)
                continue
        else:
            options = candidates.get(field, [])
            if field not in conflicts and options and all(isclose(value, v) for v, _, _ in options):
                _, proof, chunk_id = options[0]
                sources[field] = dict(page=proof.page, quote=proof.quote, chunk_id=chunk_id)
                continue
        missing[field] = value

    # A window is a pair, never assemble its boundaries from different sources.
    low, high = "voltage_low_V", "voltage_high_V"
    if sources.get(low) != sources.get(high):
        for field in (low, high):
            if field in sources:
                missing[field] = getattr(record, field)
                del sources[field]
    proofs = list(record.condition_evidence)
    if header and header[1] not in proofs:
        proofs.append(header[1])
    for proof in proofs:
        fields = [
            k
            for k in proof.fields
            if sources.get(k, {}).get("quote") == proof.quote
            and sources[k]["page"] == proof.page
            and "chunk_id" in sources[k]
        ]
        if fields:
            evidence.append(proof.model_copy(update={"fields": fields}))
    if (sample_source := binding_detail.get("sample_source")) and sample_source["field"] in sources:
        evidence.append(
            ConditionEvidence(
                page=sample_source["page"],
                quote=sample_source["quote"],
                fields=[sample_source["field"]],
            )
        )
    extra = {}
    if (
        located
        and binding != "unresolved"
        and record.modality == "text"
        and all(k in missing and k not in local and k not in conflicts for k in WINDOW)
        and not any(candidates.get(k) for k in WINDOW)
    ):
        scoped = record.model_copy(update={"evidence_quote": scope})
        match = window_evidence(scoped, pages, _body_pages(pages), names, sources)
        if match and not conflicts.intersection(match.required_fields):
            extra["window_binding"] = match.kind
            eligible = set(missing).difference(conflicts, local, candidates)
            for chunk_id, proof in match.proofs:
                fields = [k for k in proof.fields if k in eligible]
                for k in fields:
                    source = dict(page=proof.page, quote=proof.quote, chunk_id=chunk_id)
                    if k in missing:
                        sources[k] = source
                        del missing[k]
                    else:
                        sources[k].setdefault("corroboration", []).append(source)
                if fields:
                    evidence.append(proof.model_copy(update={"fields": fields}))
    updated = record.model_copy(update={**dict.fromkeys(missing), "condition_evidence": evidence})
    return updated, dict(
        **extra,
        condition_sources=sources,
        unverified_conditions=missing,
        conflicting_evidence_fields=sorted(conflicts),
        proposed_evidence=[p.model_dump() for p in record.condition_evidence],
    )
