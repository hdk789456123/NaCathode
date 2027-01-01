"""Provenance and triage for MinerU tables and figure panels, independent of QA labels."""

from __future__ import annotations

import re

from .retrieval_corpus import file_sha


def row_origin(headers, row, screen, *, caption="", context=()):
    if screen == "review":
        return "review"
    if row is None:
        return "table_overview"
    refs = [
        v.strip()
        for k, v in zip(headers, row, strict=True)
        if re.search(r"\b(?:ref(?:erence)?s?\b|source\b)", k, re.I)
    ]
    citation = r"\[\s*\d+[\d\s,–-]*\]"
    cited = bool(re.search(citation, row[0]))
    if refs:
        if all(re.fullmatch(r"(?:this|present) (?:work|study|paper)", s, re.I) for s in refs):
            return "unresolved" if cited else "this_work_candidate"
        if all(re.fullmatch(r"[\d\s\[\],.()–-]+", s) and re.search(r"\d", s) for s in refs):
            return "other_work"
        return "unresolved"
    own = r"\b(?:measured|obtained|prepared|synthesized|performed|reported) (?:in|for) (?:this|the present) (?:work|study|paper)\b"
    if cited:
        return "unresolved" if re.search(own, caption, re.I) else "other_work"
    if re.search(r"\b(?:control|baseline|reference sample)\b", row[0], re.I):
        return "control_candidate"
    if screen != "cathode_research" or re.search(
        citation + r"|\bliterature\b|\bcomparison\b|\bprevious\b", caption, re.I
    ):
        return "unresolved"
    if re.search(own, caption, re.I):
        return "this_work_candidate"
    sample = row[0].strip()
    if len(sample) >= 3 and re.search(r"[A-Za-z]", sample):
        pattern = r"(?<![\w@./+-])" + re.escape(sample) + r"\s+(?:was|is|were)\s+" + own
        for paragraph in context:
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
                if re.search(pattern, sentence) and not re.search(citation, sentence):
                    return "this_work_candidate"
    return "unresolved"


_TYPES = {
    "cycling": r"\b(?:cycl(?:ing|ability|e life|e performance)|capacity retention)\b",
    "rate": r"\brate (?:capabilit\w+|performance|propert\w+|test\w*)\b|\bdifferent (?:current densities|rates)\b",
    "gcd": r"\bgcd\b|\b(?:charge[/ –-]+discharge|discharge[/ –-]+charge|voltage (?:profiles?|curves?))\b",
    "cv": r"\bcv\b|cyclic voltamm",
    "eis": r"\beis\b|impedance spectroscop|nyquist",
    "xrd": r"\bxrd\b|\bx-ray diffraction\b",
    "microscopy": r"\b(?:fe[ -]?)?(?:sem|(?:hr|s)?tem)\b|electron microscopy",
    "structure": r"crystal structure|schematic|lattice structure",
}


def figure_priority(caption):
    """Classify the caption, never infer what an unlabeled panel depicts."""
    if re.fullmatch(r"\s*(?:(?:journal|publisher)\s+)?logo\s*", caption, re.I):
        return "P2", ["logo"]
    if re.match(r"^\s*table\s*S?\d+", caption, re.I):
        return "P0", ["image_table"]
    tags = [tag for tag, regex in _TYPES.items() if re.search(regex, caption, re.I)]
    if {"cycling", "rate", "gcd"}.intersection(tags):
        return "P0", tags
    return ("P1", tags) if tags else ("review", ["unknown"])


async def describe_panel(panel, describer):
    """Explicit opt-in to an injected FigureDescriber. Never call from a snapshot build."""
    from pathlib import Path

    from .llm_extraction.figures import FigureRef

    if panel["action"] != "vlm_review" or not panel["figure_id"]:
        raise ValueError("panel not eligible for selective description")
    path = Path(panel["image_path"])
    if file_sha(path) != panel["image_sha256"]:
        raise ValueError("image changed")
    ref = FigureRef(
        panel["paper_id"], path, panel["caption"], panel["figure_id"], panel["image_sha256"]
    )
    record = await describer.describe(ref)
    if (
        record is None
        or record.image_sha256 != ref.sha256
        or record.figure_id != ref.figure_id
        or record.paper_id != ref.paper_id
        or record.caption != ref.caption
        or file_sha(path) != ref.sha256
        or not record.model
    ):
        raise ValueError("unbound visual description")
    # Do not promote observations or estimated values to measurements.
    d = record.description
    fields = [d.figure_type, d.x_axis.label, d.y_axis.label, *d.series]
    return dict(
        panel_id=panel["panel_id"],
        description=" | ".join(s for s in fields if s),
        numeric_use_allowed=False,
        measurement_eligible=False,
        record=record.model_dump(),
    )


def table_method(caption, headers):
    """Identify method clues separately from authorship and measurement eligibility."""
    text = " ".join([caption, *headers])
    for label, pattern in (
        ("literature_comparison", r"\bcomparison\b.*\bref"),
        ("charge_analysis", r"\bbader\b"),
        ("elemental_analysis", r"ICP[- ]OES|atomic percentage"),
        ("impedance_or_fit", r"impedance|equivalent circuit|R_\{?ct"),
        ("structural_refinement", r"rietveld|refine(?:d|ment)|lattice parameter"),
        ("transport", r"conductivity|transference number|slope"),
        ("oxidation_state", r"oxidation state|oxygen vacancy"),
    ):
        if re.search(pattern, text, re.I | re.S):
            return label
    return "unresolved"


def reviewed_text(raw, normalized, pdf_sha, reviews):
    """Require an exact PDF and raw chunk binding for a reviewed transcription."""
    import hashlib

    key = hashlib.sha256(raw.encode()).hexdigest()
    record = reviews.get(key)
    if not record or record["pdf_sha256"] != pdf_sha:
        return normalized, None
    if record["before"] != normalized or not record["after"].strip() or not record["pages"]:
        raise ValueError("invalid transcription binding")
    return record["after"], record
