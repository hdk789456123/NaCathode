"""Conservative, local query normalization used before literature retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from backend.domain.measurement_protocol import protocol_values, sample_state
from backend.domain.query_intent import needs_numeric_evidence, split_publication_titles


@dataclass(frozen=True, slots=True)
class QueryUnderstanding:
    resolved_query: str
    intents: tuple[str, ...]
    step_back_query: str | None
    allow_hyde: bool


_REFERENCE = re.compile(
    r"(?:\bit\b|\bits\b|\bthat material\b|\bthose\b|\bthem\b|\bthis one\b|\bwhat about\b|"
    r"\bhow about\b|\bthe former\b|\bthe latter\b|它|其(?:在|的|循环|比容量|性能)|这个|那个|这种|该材料|上述|上面|前者|后者|那它|那这个|^那.{1,28}呢)",
    re.I,
)
_MATERIAL = re.compile(
    r"(?<![A-Za-z0-9])(?:(?-i:Na(?=\d|[A-Z]))[A-Za-z0-9()./+\-]*|NVP(?:F)?(?:/C)?|PBA|"
    r"(?:未碳包覆|碳包覆|氟)?磷酸钒钠|层状氧化物|聚阴离子化合物|layered oxides?|prussian blue(?: analog(?:ues)?)?|普鲁士蓝|NASICON)(?![A-Za-z0-9])",
    re.I,
)
_TITLE = re.compile(r"《[^》]{1,120}》|“[^”]{4,120}”|\"[^\"]{4,120}\"")
_METRICS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("capacity retention", re.compile(r"容量保持率|保持率|capacity\s+retention|retention", re.I)),
    (
        "specific capacity",
        re.compile(r"比放电容量|比容量|specific\s+(?:discharge\s+)?capacity|容量|capacity", re.I),
    ),
    ("voltage window", re.compile(r"电压窗口|电压范围|voltage\s+window|voltage\s+range", re.I)),
    ("voltage", re.compile(r"电压|voltage", re.I)),
    ("coulombic efficiency", re.compile(r"库仑效率|库伦效率|coulombic\s+efficiency", re.I)),
    ("energy density", re.compile(r"能量密度|energy\s+density", re.I)),
    ("diffusion coefficient", re.compile(r"扩散系数|diffusion\s+coefficient", re.I)),
    ("rate capability", re.compile(r"倍率性能|倍率特性|rate\s+capability", re.I)),
)
_CONDITIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "rate",
        re.compile(
            r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?\s*C(?![a-z])|C\s*/\s*\d+|\d+(?:\.\d+)?\s*倍率", re.I
        ),
    ),
    ("density", re.compile(r"\d+(?:\.\d+)?\s*m?A\s*(?:/\s*g|g\s*\^?[-−]1)", re.I)),
    ("cell", re.compile(r"半电池|全电池|\b(?:full|half)[- ]cells?\b", re.I)),
    ("cycles", re.compile(r"首圈|首次(?=放电)|初始(?=放电)|\d[\d,]*\s*(?:次(?:循环)?|cycles?|圈)", re.I)),
    (
        "voltage",
        re.compile(
            r"(?<![A-Za-z0-9.])(?:\d+(?:\.\d+)?\s*(?:V\s*)?(?:[-–~至到]|to|and)\s*)?\d+(?:\.\d+)?\s*V(?![A-Za-z0-9])",
            re.I,
        ),
    ),
    (
        "temperature",
        re.compile(r"[-−]?\d+(?:\.\d+)?\s*(?:°\s*C|℃|Celsius)|室温|常温|room temperature", re.I),
    ),
)
_EXPLANATORY = re.compile(
    r"为什么|为何|机理|机制|原因|衰减|相变|溶解|扩散|\bwhy\b|\bmechanism\b|\bcause\b|\bdegradation\b|\bphase transition\b",
    re.I,
)
_LOOKUP = re.compile(
    r"doi|作者|出处|来源|证据|哪篇|页码|哪一页|第\s*\d+\s*页|[图表]\s*\d|发表在哪|\b(?:fig(?:ure)?s?|tables?|pages?|sources?|authors?|references?|citations?)\b",
    re.I,
)


def _content(message: Any) -> str:
    value = getattr(message, "content", "")
    return value if isinstance(value, str) else ""


def _unique_matches(text: str, pattern: re.Pattern[str]) -> list[str]:
    values: list[str] = []
    for match in pattern.finditer(text):
        value = match.group(0).strip()
        if value and value.casefold() not in {x.casefold() for x in values}:
            values.append(value)
    return values


def resolve_followup(query: str, messages: list[Any] | None = None) -> str:
    """Resolve up to three consecutive user turns without using assistant claims."""
    current = query.strip()
    if not current or not _REFERENCE.search(current):
        return current
    users = [
        _content(message).strip()
        for message in (messages or [])
        if getattr(message, "type", None) in {"human", "user"}
        or getattr(message, "role", None) in {"human", "user"}
    ]
    if users and users[-1] == current:
        users.pop()
    prior = ""
    for item in users[-3:]:
        prior = _inherit(item, prior)
    return _inherit(current, prior)


# Local sample labels are scoped to the user's turn. Never use planner entities or
# assistant-generated strings to manufacture a sample identity.
_SAMPLE_LABEL = re.compile(
    r"(?<![A-Za-z0-9@/_.+-])(?:[A-Z][A-Za-z0-9]*(?:[.@/+–−-][A-Za-z0-9]+)*"
    r"(?:\s+[A-Z][a-z]?[A-Z][a-z]?[A-Z]?[0-9]+)?)(?![A-Za-z0-9@/_+-])"
)
_NON_SAMPLES = {"PDF", "DOI", "XRD", "SEM", "TEM", "RAG", "ICE", "SOC", "EIS", "GCD", "CV", "BET", "XPS"}


def _subjects(text: str) -> list[str]:
    labels = []
    known = list(_MATERIAL.finditer(text))
    for match in _SAMPLE_LABEL.finditer(text):
        if any(m.start() <= match.start() and match.end() <= m.end() for m in known):
            continue
        token = match.group()
        if token in _NON_SAMPLES or len(re.findall("[A-Z]", token)) < 2:
            continue
        if re.match(r"\s*(?:电解液|electrolyte\b)", text[match.end():], re.I):
            continue
        if len(token) >= 3 or _MATERIAL.fullmatch(token):
            labels.append(token)
    # A family/formula nested inside a compound label is not a second subject.
    nested = [m.group() for m in known if not any(m.group() in label for label in labels)]
    labels.extend(nested)
    return list(dict.fromkeys(labels))


def _inherit(current: str, prior: str) -> str:
    if not prior or not _REFERENCE.search(current):
        return current
    current_titles = _unique_matches(current, _TITLE)
    prior_titles = _unique_matches(prior, _TITLE)
    current_body, prior_body = (_TITLE.sub(" ", text) for text in (current, prior))
    current_materials = _subjects(current_body)
    prior_materials = _subjects(prior_body)
    if not (prior_materials or prior_titles) or len(prior_titles) > 1:
        return current
    if current_titles and current_titles != prior_titles:
        return current
    if current_materials and current_materials != prior_materials:
        return current
    if len(prior_materials) > 1:
        return current

    inherited: list[str] = []
    inherited.extend(title for title in prior_titles if title.casefold() not in current.casefold())
    inherited.extend(
        material for material in prior_materials if material.casefold() not in current.casefold()
    )

    if not _metric_intents(current_body):
        inherited.extend(_metric_intents(prior_body))

    for material in current_materials:
        current_body = current_body.replace(material, " ")
    for material in prior_materials:
        prior_body = prior_body.replace(material, " ")
    new_rate = any(p.search(current_body) for k, p in _CONDITIONS if k in {"rate", "density"})
    for field, pattern in _CONDITIONS:
        if new_rate and field in {"rate", "density"}:
            continue
        if not pattern.search(current_body):
            values = _unique_matches(prior_body, pattern)
            if len(values) > 1:
                return current
            inherited.extend(values)

    context = list(dict.fromkeys(inherited))
    return " ".join([*context, current]) if context else current


def _metric_intents(query: str) -> list[str]:
    found = [match for _, pattern in _METRICS for match in pattern.finditer(query)]
    selected: list[re.Match[str]] = []
    for match in sorted(found, key=lambda item: (-(item.end() - item.start()), item.start())):
        if not any(match.start() < old.end() and old.start() < match.end() for old in selected):
            selected.append(match)
    selected.sort(key=lambda item: item.start())
    return [match.group(0) for match in selected]


_JOIN = re.compile(r"(?:\s|[、,，]|以及|并且|和|与|及|还有|并|and|also|&)+", re.I)
_TOPICS = re.compile(
    r"合成方法|制备方法|合成工艺|循环稳定性|衰减机理|衰减机制|失效机制|改性策略|晶体结构|"
    r"synthesis methods?|cycling stability|degradation mechanisms?|crystal structure",
    re.I,
)


def _split_clause(body: str, phrases: list[str]) -> list[str]:
    """Split a parallel list only. Keep shared text on BOTH sides of the list."""
    if not 2 <= len(phrases) <= 3 or len(set(phrases)) != len(phrases):
        return []
    if any(len(part.strip()) < 2 for part in phrases):
        return []
    # A planner may suggest spans, but never a new material, condition or claim.
    for part in phrases:
        if _MATERIAL.search(part) or re.search(r"\d|[；;]", part):
            return []
    positions = []
    offset = 0
    for part in phrases:
        start = body.find(part, offset)
        if start < 0:
            return []
        offset = start + len(part)
        positions.append((start, offset))
    for (_, end), (start, _) in zip(positions, positions[1:], strict=False):
        if start <= end or not _JOIN.fullmatch(body[end:start]):
            return []
    prefix, suffix = body[: positions[0][0]], body[positions[-1][1] :]
    return [f"{prefix}{part}{suffix}".strip() for part in phrases]


def _intents(query: str, phrases: list[str]) -> tuple[str, ...]:
    titles, body = split_publication_titles(query)
    if len(titles) > 1:
        return (query,)
    clauses = [part.strip() for part in re.split(r"[；;]+", body) if part.strip()]
    if len(clauses) == 1:
        # Split separately qualified requests (e.g. capacity at 1C and retention
        # at 5C) only when each side has its own metric and explicit scope.
        parts = re.split(r"\s*(?:以及|和|与|，|,|\band\b)\s*", body, flags=re.I)
        if (
            2 <= len(parts) <= 3
            and all(_metric_intents(part) for part in parts)
            and (
                all(_MATERIAL.search(part) for part in parts)
                or all(protocol_values(part) for part in parts)
            )
        ):
            clauses = parts
    if len(clauses) == 1:
        terms = _metric_intents(body) + _TOPICS.findall(body)
        terms.sort(key=body.index)
        clauses = _split_clause(body, terms) or _split_clause(body, phrases)
    elif len(clauses) > 1:
        # Only inherit a subject across clauses if it is unique. Never copy a
        # test condition from one experiment into another.
        subjects = _unique_matches(body, _MATERIAL)
        if len(subjects) == 1:
            clauses = [c if _MATERIAL.search(c) else f"{subjects[0]} {c}" for c in clauses]
        elif any(not _MATERIAL.search(c) for c in clauses):
            return (query,)
    if len(clauses) < 2:
        return (query,)
    prefix = f"《{titles[0]}》 " if titles else ""
    return tuple(dict.fromkeys(prefix + part for part in clauses[:3]))


def query_plan(
    query: str, messages: list[Any] | None = None, *, phrases: list[str] | None = None
) -> QueryUnderstanding:
    resolved = resolve_followup(query, messages)
    titles, body = split_publication_titles(resolved)
    intents = _intents(resolved, phrases or [])
    conditions = _MATERIAL.sub(" ", body)
    explanatory = bool(_EXPLANATORY.search(body))
    precise = (
        titles
        or _LOOKUP.search(body)
        or needs_numeric_evidence(conditions)
        or protocol_values(conditions)
        or sample_state(body)
        or any(pattern.search(conditions) for _, pattern in _CONDITIONS)
        or (_metric_intents(body) and not explanatory)
        or re.search(r"多少|为几|数值|\d\s*(?:%|mAh|Wh|K\b)|\bhow (?:many|much)\b", body, re.I)
    )
    step_back = None
    subjects = _unique_matches(body, _MATERIAL)
    if explanatory and not precise and len(subjects) <= 1:
        subject = subjects[0] if subjects else ""
        topic = next(
            (
                label
                for pattern, label in (
                    (r"衰减|失效|degradation|fade", "capacity degradation"),
                    (r"相变|phase transition", "phase transitions"),
                    (r"扩散|diffusion", "sodium ion diffusion"),
                    (r"溶解|dissolution", "transition metal dissolution"),
                )
                if re.search(pattern, body, re.I)
            ),
            "electrochemical performance",
        )
        step_back = f"{subject} sodium-ion cathode {topic} mechanisms".strip()
    enough_text = len(body.split()) >= 4 or len(re.findall(r"[一-鿿]", body)) >= 6
    allow_hyde = (
        not precise
        and enough_text
        and bool(
            subjects
            or re.search(
                r"capacity|cathode|material|retention|mechanis|performance|容量|材料|正极|保持率|性能",
                body,
                re.I,
            )
        )
    )
    return QueryUnderstanding(resolved, intents, step_back, allow_hyde)
