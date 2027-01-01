"""Query-intent heuristics shared by the planner and retrieval (plan v2, R4)."""

from __future__ import annotations

import re

# 带条件的定量/筛选/排序问题：需要数值阈值或排序，并出现性能指标或单位
QUANT_CONDITION = re.compile(
    r"超过|高于|低于|不低于|不超过|大于|小于|最高|最低|排名|前\s*\d+|top\s*\d+"
    r"|more than|less than|higher than|lower than|at least|above|below|exceed|highest|lowest|"
    r"\b(?:over|under|at most|no more than|no less than)\s*\d|[<>≥≤]\s*\d",
    re.IGNORECASE,
)
QUANT_MEASURE = re.compile(
    r"mAh|容量|capacity|retention|保持率|电压|voltage|库仑|coulombic|能量密度|energy density"
    r"|扩散系数|diffusion coefficient|\d+\s*(?:C\b|cycles?|圈)",
    re.IGNORECASE,
)
GRAPH_STATISTICS = re.compile(
    r"统计|均值|平均值|记录数|多少|数量|\b(?:statistics|count|mean|minimum|maximum|average)\b",
    re.IGNORECASE,
)


def requests_graph_statistics(query: str) -> bool:
    # Average voltage is a measured property, not necessarily an aggregation request.
    text = re.sub(r"average\s+voltage|平均电压", "voltage", query, flags=re.IGNORECASE)
    return bool(GRAPH_STATISTICS.search(text))


def is_quantitative_query(query: str) -> bool:
    return bool((QUANT_CONDITION.search(query) or requests_graph_statistics(query)) and QUANT_MEASURE.search(query))


_QUOTED_TITLE = re.compile(
    r'(?:(?:\b(?:paper|article|study|publication)\s+(?:en)?titled|题为|论文名为)\s*'
    r'["“《](?P<named>[^"”》]+)["”》]|《(?P<book>[^》]+)》|'
    r'^In\s+["“](?P<short>[^"”]+)["”]\s*[,，])',
    re.IGNORECASE,
)


def split_publication_titles(query: str) -> tuple[tuple[str, ...], str]:
    """Keep publication constraints separate from sample and property terms."""
    titles = tuple((m["named"] or m["book"] or m["short"]).strip() for m in _QUOTED_TITLE.finditer(query))
    return titles, " ".join(_QUOTED_TITLE.sub(" ", query).split())


def needs_numeric_evidence(query: str) -> bool:
    """Also protect single measurements that need no graph ranking."""
    _, text = split_publication_titles(query)
    return is_quantitative_query(text) or bool(
        QUANT_MEASURE.search(text)
        and re.search(
            r"\d+(?:\.\d+)?\s*(?:C\b|C(?=[一-鿿])|cycles?\b|圈|次|m?A|V\b|%|°C)"
            r"|what (?:was|is) (?:the )?(?:specific )?(?:capacity|retention|voltage)\b|为几|是多少",
            text, re.IGNORECASE,
        )
    )


def numeric_search_terms(query: str) -> list[str]:
    """Separate requested properties without dropping shared constraints."""
    _, text = split_publication_titles(query)
    return [
        term for pattern, term in (
            (r"保持率|retention", "capacity retention cycling stability"),
            (r"比容量|容量(?!保持率)|mAh|capacity(?! retention)", "specific discharge capacity"),
            (r"电压|voltage", "voltage window"),
            (r"库仑|coulombic", "coulombic efficiency"),
            (r"能量密度|energy density", "energy density"),
        ) if re.search(pattern, text, re.IGNORECASE)
    ]
