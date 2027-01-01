"""One-hop, source-located condition suggestions for an isolated PDF measurement view."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterable
from functools import lru_cache

from backend.domain.measurement_protocol import protocol_values, sample_state
from backend.infrastructure.graph.condition_backfill import voltage_windows

LOW, HIGH = "voltage_low_V", "voltage_high_V"
TEMP, LABEL = "temperature_C", "temperature_label"
RATE, CURRENT, CYCLE = "c_rate", "current_density_mA_g", "cycle_number"
FIELDS = {LOW, HIGH, TEMP, RATE, CURRENT, CYCLE}
_DASH = str.maketrans("−–‐‑—", "-----")
_CELL = re.compile(r"\b(half|full)[ -]?(?:cells?|batter(?:y|ies))\b", re.I)
_TEST = re.compile(
    r"galvanostatic|electrochemical (?:tests?|measurements?|performance)|charge[ /-]+discharge|charg(?:ing|ed)|discharg(?:ing|ed)|cycl(?:ing|ed)|\bGCD\b|\bGITT\b|battery test",
    re.I,
)
_UNSAFE = re.compile(
    r"\b(?:expos\w*|stor(?:ed|age)|dry(?:ing)?|dried|anneal\w*|calcin\w*|sinter\w*|heat\w*|synthesi\w*|formation|activat\w*|precycl\w*|respectively|whereas|except|unless|not|different temperatures|various temperatures)\b|\b(?:EIS|CV)\b|impedance|voltammetr|\d\s*C\s*(?:=|corresponds|is defined)|(?:=|equivalent to)\s*1\s*C\b|(?:\d|°C)\s*(?:,|and|to|or|[-/])\s*-?\d+(?:\.\d+)?\s*(?:°\s*C|C\b|m?A\b)",
    re.I,
)
_GITT = re.compile(r"\bGITT\b|intermittent titration", re.I)
_ROOM = re.compile(r"\b(room|ambient)[ -]+temperature\b", re.I)
_PANEL = re.compile(r"\bFig(?:ure)?\.?\s*(S?\d+)\s*\(?([a-z])\b", re.I)


def _clean(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_DASH)


@lru_cache(maxsize=64)
def _index(text: str):
    chars, offsets = [], []
    for i, char in enumerate(text):
        for ch in _clean(char):
            if not ch.isspace():
                chars.append(ch)
                offsets.append(i)
    return "".join(chars), offsets


def locate(text: str, page: int, quote: str) -> dict | None:
    """Offsets refer to the caller's page text. A repeated excerpt is ambiguous."""
    needle = "".join(_clean(quote).split())
    if not needle or "..." in needle:
        return None
    haystack, offsets = _index(text)
    pos = haystack.find(needle)
    if pos < 0 or haystack.find(needle, pos + 1) >= 0:
        return None
    start, end = offsets[pos], offsets[pos + len(needle) - 1] + 1
    return dict(page=page, start=start, end=end, quote=text[start:end])


def _stage(text):
    for name, pattern in (
        ("gitt", _GITT.pattern),
        ("eis", r"\bEIS\b|impedance"),
        ("cv", r"\bCV\b|voltammetr"),
        ("formation", r"formation|activat\w*|precycl\w*"),
        ("return", r"return\w*|recover\w*|back to"),
        ("rate", r"rate (?:capability|test|performance)"),
        ("initial", r"\b(?:initial|first|1st)\b"),
        ("cycling", r"after \d+ cycles|cycling|cycled|\d+(?:th|nd|rd) cycle"),
    ):
        if re.search(pattern, text, re.I):
            return name
    return None


def _contains(text, sample):
    return bool(
        sample and re.search(r"(?<![\w./-])" + re.escape(_clean(sample)) + r"(?![\w/-]|\.\d)", text)
    )


def _values(text):
    text = re.sub(r"g\s*-\s*1\b", "g-1", _clean(text))
    text = re.sub(r"°\s*C", "°C", text)
    text = re.sub(r"(?<![\d.])-\s+(?=\d+(?:\.\d+)?\s*°C)", "-", text)
    values = protocol_values(text)
    values.pop(CYCLE, None)
    for n in re.findall(r"\bafter\s+(\d+)\s+cycles\b", text, re.I):
        values.setdefault(CYCLE, set()).add(int(n))
    for label in _ROOM.findall(text):
        values.setdefault(LABEL, set()).add(label.lower() + "_temperature")
    return values


def _same_run(row, other):
    """Callers supply only original rows from the same frozen G2 sample group."""
    if not row.get("material_mention") or row.get("cell_type") not in ("half", "full"):
        return False
    if any(
        row.get(k) != other.get(k)
        for k in (
            "paper_id",
            "material_mention",
            "cell_type",
            "property",
            "cycle_number",
            "capacity_direction",
            "retention_basis",
        )
    ):
        return False
    a, b = (_clean(r.get("evidence_quote") or "") for r in (row, other))
    stage = _stage(a)
    if (
        not stage
        or stage != _stage(b)
        or sample_state(a) != sample_state(b)
        or sample_state(a) == "ambiguous"
    ):
        return False
    panels = set(_PANEL.findall(a))
    shared = len(panels) == 1 and panels == set(_PANEL.findall(b))
    if shared and (
        not _contains(a, row["material_mention"]) or not _contains(b, row["material_mention"])
    ):
        return False
    if not shared and (a != b or row.get("evidence_page") != other.get("evidence_page")):
        return False
    if any(
        row.get(k) is not None and other.get(k) is not None and row[k] != other[k] for k in FIELDS
    ):
        return False
    return any(row.get(k) is not None and row[k] == other.get(k) for k in (RATE, CURRENT))


def _direct_quantity(row, text):
    """One capacity or percentage in the same sample-specific clause."""
    if row.get("property") == "specific_capacity" and row.get("unit") == "mAh/g":
        unit = r"mA\s*h\s*(?:/\s*g|g\s*\^?-\s*1)"
    elif (
        row.get("property") in ("capacity_retention", "initial_coulombic_efficiency")
        and row.get("unit") == "%"
    ):
        unit = r"%"
    else:
        return False
    if re.search(
        r"[;；]|\b(?:while|vs|compared|from|then|before|sequentially|successively|and then)\b|\d\s*(?:and|or|/|,|to|-)\s*\d+([.]\d+)?\s*"
        + unit,
        text,
        re.I,
    ):
        return False
    hits = re.findall(r"(?<![.\d/-])(\d+(?:\.\d+)?)\s*" + unit, text)
    return len(hits) == 1 and row.get("value") == float(hits[0])


def _scope(row, main, quote, mixed_cells, samples, context, direct):
    cell = row.get("cell_type")
    if cell not in ("half", "full") or not row.get("material_mention"):
        return "missing_scope"
    for text in (main, quote):
        cells = {c.lower() for c in _CELL.findall(text)}
        if cell == "full" and re.search(
            r"\b(?:vs\.?|versus)\s*Na(?:\+)?\s*/\s*Na|sodium (?:metal )?as (?:the )?counter",
            text,
            re.I,
        ):
            return "cell_conflict"
        if cells and cells != {cell}:
            return "cell_conflict"
    if mixed_cells and not _CELL.search(quote):
        return "mixed_cell_protocol"
    if (
        _UNSAFE.search(quote)
        or re.search(r"\d\s*,\s*(?:and\s*)?-?\s*\d", quote)
        or (not direct and not _TEST.search(quote))
    ):
        return "unclear_test"
    state = sample_state(main)
    if state == "ambiguous" or sample_state(quote) not in (None, state):
        return "state_conflict"
    named = {s for s in samples if _contains(quote, s)}
    if named and named != {row["material_mention"]}:
        return "sample_conflict"
    stage, protocol = _stage(main), _stage(quote)
    if stage in ("eis", "cv", "formation") or (protocol and stage and stage != protocol):
        return "stage_conflict"
    if protocol == "gitt":
        if row.get("property") != "diffusion_coefficient" or not _GITT.search(context):
            return "stage_conflict"
        if re.search(r"\b(?:EIS|CV)\b|impedance|voltammetr", context, re.I):
            return "stage_conflict"
    elif row.get("property") == "diffusion_coefficient" or stage == "gitt":
        return "stage_conflict"
    if (
        protocol == "initial"
        and row.get("cycle_number") not in (None, 1)
        and not re.search(r"\b(?:first|initial) (?:three|3) cycles", quote, re.I)
    ):
        return "stage_conflict"
    if protocol == "initial" and row.get("cycle_number") is not None and row["cycle_number"] > 3:
        return "stage_conflict"
    if protocol in ("initial", "return", "rate") and stage != protocol:
        return "stage_conflict"
    return ""


def recover(
    row: dict,
    requested: Iterable[str],
    page_text: Callable[[str, int], str],
    *,
    peers: Iterable[tuple[str, dict]] = (),
    samples: Iterable[str] = (),
    mixed_cells=False,
):
    """Return changes and per-field reasons, without editing a record or inferring Celsius."""
    wanted = {k for k in requested if k in FIELDS and row.get(k) is None}
    reasons = {k: "no_bound_protocol" for k in wanted}
    if not wanted:
        return {}, reasons
    paper = row["paper_id"]

    def bind(rec):
        pg = rec.get("evidence_page")
        if not isinstance(pg, int) or pg < 1:
            return None
        return locate(page_text(paper, pg), pg, rec.get("evidence_quote") or "")

    anchor = bind(row)
    if not anchor:
        return {}, dict.fromkeys(wanted, "main_not_located")
    main = _clean(anchor["quote"])
    page = page_text(paper, anchor["page"])
    start = (
        max(anchor["start"] - 1000, 0)
        if row.get("property") == "diffusion_coefficient"
        else anchor["start"]
    )
    context = _clean(page[start : anchor["end"]])
    observed = _values(main)
    options = defaultdict(dict)
    blocked = set()
    names = set(samples) | {row.get("material_mention")}
    sources = [(None, row, anchor)]
    for mid, peer in peers:
        if (
            _same_run(row, peer)
            and (support := bind(peer))
            and not _scope(
                row,
                _clean(support["quote"]),
                _clean(support["quote"]),
                mixed_cells,
                names,
                _clean(support["quote"]),
                True,
            )
        ):
            sources.append((mid, peer, support))
    for donor, source, support in sources:
        refs = list(source.get("reported_evidence") or [])
        if _contains(main, row.get("material_mention")) and donor is None:
            refs.append({**anchor, "fields": sorted(wanted)})
        for ref in refs:
            fields = wanted.intersection(ref.get("fields") or [])
            pg = ref.get("page")
            if not fields or not isinstance(pg, int) or pg < 1:
                continue
            evidence = locate(page_text(paper, pg), pg, ref.get("quote") or "")
            if not evidence:
                for k in fields:
                    reasons[k] = "protocol_not_located"
                continue
            text = _clean(evidence["quote"])
            values = _values(text)
            local = _contains(text, row.get("material_mention")) and anchor == evidence
            direct = local and _direct_quantity(row, text)
            issue = _scope(row, main, text, mixed_cells, names, context, direct)
            if issue:
                for k in fields:
                    reasons[k] = issue
                continue
            if any(
                len(v) != 1
                or (k in FIELDS and row.get(k) is not None and row[k] not in v)
                or (k in observed and observed[k] != v)
                for k, v in values.items()
            ):
                blocked.update(fields)
                continue
            if LABEL in values and (TEMP in observed or TEMP in values):
                values.pop(LABEL)
            if TEMP in values and LABEL in observed and LABEL not in _values(text):
                blocked.add(TEMP)
            matches = {k for k in values if row.get(k) is not None and row[k] in values[k]}
            window = bool(voltage_windows(text))
            paired = window and {LOW, HIGH} <= matches
            if (
                local
                and not direct
                and row.get("property")
                in ("specific_capacity", "capacity_retention", "initial_coulombic_efficiency")
            ):
                continue
            pulse = _GITT.search(text) and re.search("pulse", text, re.I)
            for k in sorted(fields):
                key = LABEL if k == TEMP and LABEL in values else k
                if key not in values or (key == LABEL and row.get(LABEL) is not None):
                    continue
                value = next(iter(values[key]))
                if key in (LOW, HIGH) and (
                    not window
                    or not {LOW, HIGH} <= values.keys()
                    or not 0 <= min(values[LOW]) < min(values[HIGH]) <= 6
                ):
                    continue
                if key in (RATE, CURRENT, CYCLE) and (value <= 0 or not math.isfinite(value)):
                    continue
                if donor and (
                    key == LABEL
                    or source.get(key) != value
                    or not _contains(text, row["material_mention"])
                ):
                    continue
                if key == CYCLE and (not local or _stage(main) in ("initial", "return", "rate")):
                    continue
                if (
                    key in (RATE, CURRENT)
                    and re.search(
                        r"\b(?:rate capability|various rates|different rates|return\w*|recover\w*)\b",
                        text,
                        re.I,
                    )
                    and not direct
                ):
                    continue
                if key in (RATE, CURRENT) and not (
                    local or pulse or (paired and {RATE, CURRENT} & matches)
                ):
                    continue
                if not (local or pulse or paired or {RATE, CURRENT} & matches):
                    continue
                if (
                    not local
                    and not pulse
                    and not _contains(text, row["material_mention"])
                    and not re.search(
                        r"\b(?:cells?|batteries|tests?|measurements?|GCD|galvanostatic|electrochemical)\b",
                        text,
                        re.I,
                    )
                ):
                    continue
                method = "peer" if donor else "main" if local else "protocol"
                proof = [anchor]
                if donor:
                    proof.append(support)
                if pulse and start < anchor["start"]:
                    proof.append(
                        dict(
                            page=anchor["page"],
                            start=start,
                            end=anchor["end"],
                            quote=page[start : anchor["end"]],
                        )
                    )
                if evidence not in proof:
                    proof.append(evidence)
                options[k].setdefault(
                    (key, value),
                    dict(
                        field=key,
                        original=None,
                        recovered=value,
                        reason=method,
                        donor=donor,
                        evidence=proof,
                        cross_page=any(e["page"] != anchor["page"] for e in proof),
                    ),
                )
    changes = {}
    for k, alternatives in options.items():
        if len(alternatives) > 1:
            blocked.add(k)
    if blocked & {LOW, HIGH}:
        blocked.update({LOW, HIGH} & wanted)
    for k in wanted:
        if k in blocked:
            reasons[k] = "conflicting_evidence"
        elif len(options[k]) == 1:
            change = next(iter(options[k].values()))
            changes[change["field"]] = change
            if change["field"] == LABEL:
                reasons[k] = "qualitative_only"
            else:
                reasons.pop(k)
    if any(
        k in changes and row.get(other) is None and other not in changes
        for k, other in ((LOW, HIGH), (HIGH, LOW))
    ):
        for k in (LOW, HIGH):
            if changes.pop(k, None):
                reasons[k] = "incomplete_window"
    return changes, reasons
