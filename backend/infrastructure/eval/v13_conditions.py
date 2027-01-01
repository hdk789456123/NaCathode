"""Development-only Q6 projection of unambiguous, explicitly requested source records."""

import math
from decimal import Decimal

from backend.infrastructure.ingestion.llm_extraction.schemas import CANONICAL_UNITS
from backend.infrastructure.tools.record_lookup import UnsupportedTemplateQuery, norm, parse_lookup


def bind_conditions(query, documents):
    try:
        route = parse_lookup(query)
    except UnsupportedTemplateQuery:
        route = None
    if not route or route[0] != "source_record_lookup":
        return {"status": "outside_projection"}
    request = route[1]
    prop = request["property"]
    matches = []
    for clause in request["conditions"]:
        required = {k: v for k, v in clause.items() if v is not None}
        candidates = {}
        for doc in documents:
            m = doc.metadata
            if (
                m.get("retrieval_channel") != "graph_query"
                or m.get("property") != prop
                or m.get("unit") != CANONICAL_UNITS[prop]
                or norm(m.get("material_mention", "")) != request["sample"]
                or norm(m.get("source_title", "")) != norm(request["paper_title"])
                or not all(
                    m.get(k) for k in ("paper_id", "page", "measurement_id", "evidence_quote")
                )
                or any(m.get(k) != v for k, v in required.items())
                or type(m.get("value")) not in (int, float)
                or not math.isfinite(m["value"])
            ):
                continue
            key = (m["paper_id"], m["measurement_id"], m["value"])
            candidates[key] = dict(
                paper=m["paper_id"],
                page=m["page"],
                id=m["measurement_id"],
                material=m["material_mention"],
                conditions=required,
                value=m["value"],
                unit=m["unit"],
                property=prop,
            )
        if len(candidates) != 1:
            return dict(
                status="ambiguous" if candidates else "missing",
                clause=required,
                candidates=len(candidates),
            )
        matches.append(next(iter(candidates.values())))
    if len({r["paper"] for r in matches}) != 1 or len({r["id"] for r in matches}) != len(matches):
        return {"status": "incompatible_sources"}
    values = [Decimal(str(r["value"])) for r in matches]
    return dict(
        status="bound",
        records=matches,
        unit="percentage points"
        if len(values) == 2 and matches[0]["unit"] == "%"
        else matches[0]["unit"],
        value=float(values[0] if len(values) == 1 else abs(values[0] - values[1])),
    )
