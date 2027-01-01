"""Structure-aware indexing of registry-bound MinerU objects. No model calls."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .loaders import _expand_table_grid, _flatten_header_rows, _parse_html_table_rows
from .retrieval_corpus import SCHEMA, canonical, file_sha, source_fields, value_sha
from .structured_evidence import figure_priority, reviewed_text, row_origin, table_method
from .text_normalization import normalize_scientific_text


@dataclass(frozen=True)
class Budget:
    length: Callable[[str], int]
    target: int = 384
    maximum: int = 512
    overlap: int = 64
    parent: int = 1536
    minimum: int = 100


# Private-use characters are font-dependent. Only accept complete, known words.
_LIGATURES = str.maketrans({"\ue103": "fi", "\ue09d": "ft", "\ue104": "fl"})
_WORDS = frozenset(
    [
        "after",
        "afterward",
        "shifts",
        "shift",
        "software",
        "often",
        "draft",
        "specific",
        "specifically",
        "significantly",
        "significant",
        "first",
        "refinement",
        "refinements",
        "confirming",
        "confirmed",
        "confirm",
        "benefiting",
        "findings",
        "profiles",
        "financial",
        "configurational",
        "fitting",
        "modified",
        "configuration",
        "refined",
        "filling",
        "profile",
        "beneficial",
        "influence",
        "confining",
        "purification",
        "final",
        "filled",
        "microfiber",
        "filter",
        "deficit",
        "film",
    ]
)


def _repair_word(match):
    word = match[0].translate(_LIGATURES)
    return word if word.lower() in _WORDS else match[0]


def review_flags(raw):
    text = normalize(raw)
    flags = []
    if re.search(r"(?<![\d.])\d+\.\s+\d+\s*(?:mA|[CV%])", text):
        flags.append("ambiguous_decimal")
    if re.search(r"[\ue000-\uf8ff�]", text):
        flags.append("unknown_glyph")
    if re.search(r"[\ue103\ue09d\ue104]", raw) and "unknown_glyph" not in flags:
        flags.append("lexical_ligature_repaired")
    if re.search(r"\b\d+[BOIl]\d*\s*(?:mAh/g|mA/g|A/g|V|C|%)", text):
        flags.append("suspect_numeric_ocr")
    # Screening heuristic only. Never change a number or infer its provenance.
    if re.search(r"(?<![\d.])\d{4,}(?:\.\d+)?\s*mAh/g\b", text):
        flags.append("capacity_review")
    return flags


def normalize(text):
    # Do not join a possible footnote to an existing negative exponent.
    def repair(match):
        unit = normalize_scientific_text(match[1], case_sensitive_units=True)
        unit = re.sub(r"[\s·:]", "", unit)
        return {"mAhg-": "mAh/g", "mAg-": "mA/g", "Whkg-": "Wh/kg"}.get(unit, match[0])

    if "<sup>1</sup>" in text:
        text = re.sub(
            r"(?<![A-Za-z])((?:(?:mA\s*h?|Wh)\s*)?\$[^$\n]{1,145}\$)\s*<sup>1</sup>", repair, text
        )
    text = re.sub(r"<su[bp]>(.*?)</su[bp]>", r"\1", text, flags=re.I)
    text = re.sub(r"(?<!\w)[a-zA-Z]*[\ue103\ue09d\ue104][a-zA-Z]*(?!\w)", _repair_word, text)
    text = normalize_scientific_text(text, case_sensitive_units=True)
    text = re.sub(r"°\s+C\b", "°C", text)
    return re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s+(m?V)\b", r"\1–\2 \3", text)


_PROTECTED = re.compile(
    r"(?<!\\)\$\$.*?(?<!\\)\$\$|(?<!\\)\$[^$\n]*(?<!\\)\$"
    r"|[+-]?\d+(?:[.]\d+)?(?:\s*[-–−]\s*\d+(?:[.]\d+)?)?\s*(?:mA\s*h?|A|Wh|W|mV|V|°\s*C|[Cc]ycles?\b|次循环|C|%)(?:\s*[·/]?\s*k?g(?:\s*(?:[−-]1|⁻¹))?)?"
    r"|<su[bp]>.*?</su[bp]>",
    re.S,
)
_SENT = re.compile(r"(?<=[.?!。！？])\s+|\n\s*\n")
_REF = re.compile(r"\b(fig(?:ure)?s?\.?|table)\s*(S?\d+)[a-z]?(?!\w)", re.I)


def refs(text):
    return {
        ("table" if m[1].lower() == "table" else "fig") + ":" + m[2].lower()
        for m in _REF.finditer(text)
    }


def chunks(text, budget):
    """Return raw offsets. Never truncate a protected span or drop trailing text."""
    if not 0 <= budget.overlap < budget.target <= budget.maximum:
        raise ValueError("invalid token budget")

    def size(a, b):
        return budget.length(normalize(text[a:b]))

    if size(0, len(text)) <= budget.maximum:
        if text:
            yield 0, len(text)
        return
    spans = [m.span() for m in _PROTECTED.finditer(text)]

    def safe(i):
        return not any(a < i < b for a, b in spans)

    sentences = [
        m.end()
        for m in _SENT.finditer(text)
        if safe(m.end()) and not re.search(r"\b(?:Fig|Eq|Dr|vs|al|No)\.$", text[: m.start()], re.I)
    ]
    words = [m.end() for m in re.finditer(r"\s+", text) if safe(m.end())]
    start = last = 0
    while start < len(text):
        if size(start, len(text)) <= budget.maximum:
            yield start, len(text)
            break

        def choose(points, limit, start=start, last=last):
            options = [x for x in points if x > last]
            lo, hi = 0, len(options)
            while lo < hi:
                mid = (lo + hi) // 2
                if size(start, options[mid]) <= limit:
                    lo = mid + 1
                else:
                    hi = mid
            return options[lo - 1] if lo else None

        end = (
            choose(sentences, budget.target)
            or choose(sentences, budget.maximum)
            or choose(words, budget.target)
            or choose(words, budget.maximum)
        )
        if end is None:
            if start < last:
                start = last
                continue
            raise ValueError("unsplittable token or formula exceeds budget")
        yield start, end
        next_start = end
        for x in reversed(sentences):
            if x >= end:
                continue
            if x <= start or size(x, end) > budget.overlap:
                break
            next_start = x
        start, last = next_start, end


def table_field(header, value):
    units = set(
        re.findall(
            r"(?<![A-Za-z])(?:mAh/g|Wh/kg|mA/g|A/g|°C|mV|V|%|Ω|Å)(?![A-Za-z/])",
            normalize(header + " " + value),
        )
    )
    if re.search(r"\d\s*C\b", normalize(value)) or re.search(r"\(C\)", header):
        units.add("C")
    return dict(
        header=header,
        value=value,
        unit=next(iter(units)) if len(units) == 1 else None,
        conflicting_units=len(units) > 1,
    )


def table_structure(raw):
    # The existing parser drops empty cells. Keep their positions in the grid.
    marked = re.sub(r"(<t[dh]\b[^>]*>)\s*(?=</t[dh]>)", r"\1∅", raw, flags=re.I)
    parsed = _parse_html_table_rows(marked)
    if not parsed:
        raise ValueError("no parseable table rows")
    if any(max(cell.rowspan, cell.colspan) > 512 for row in parsed for cell in row):
        raise ValueError("unexpected table geometry")
    grid, flags = _expand_table_grid(parsed)
    depth = max(cell.rowspan for cell in parsed[0])
    if (
        len(grid) > 2
        and any(c.colspan > 1 for c in parsed[0])
        and not any(re.fullmatch(r"[+-]?[\d.]+", cell.strip()) for cell in grid[1])
    ):
        depth = max(depth, 2)
    while depth < len(grid) and all(flags[depth]):
        depth += 1
    if depth >= len(grid):
        raise ValueError("table has no identifiable data rows")
    headers = _flatten_header_rows(grid[:depth])
    lines = [" | ".join(headers)]
    for row in grid[depth:]:
        if len(row) != len(headers):
            raise ValueError("ragged table requires review")
        lines.append(" ; ".join(f"{k} = {v}" for k, v in zip(headers, row, strict=True)))
    return dict(
        headers=headers,
        rows=grid[depth:],
        header_grid=grid[:depth],
        row_fields=[
            [table_field(k, v) for k, v in zip(headers, row, strict=True)] for row in grid[depth:]
        ],
        lines=lines,
        cells=[
            [
                dict(text=c.text, rowspan=c.rowspan, colspan=c.colspan, is_header=c.is_header)
                for c in row
            ]
            for row in parsed
        ],
    )


def table_lines(raw):
    return table_structure(raw)["lines"]


def figure_groups(items):
    """Associate consecutive same-page panels ending at a numbered caption."""
    pending = []
    for i, item in enumerate(items):
        fig = item["type"] in {"chart", "image"}
        if pending and (not fig or items[pending[0]]["page_idx"] != item["page_idx"]):
            yield pending
            pending = []
        if fig:
            pending.append(i)
            if any(_REF.match(v.strip()) for _, v in source_fields(item)):
                yield pending
                pending = []
    if pending:
        yield pending


def _content_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _fields(item):
    return "\n".join(v for _, v in source_fields(item))


def markdown_offsets(items, markdown):
    """Resolve repeated fields by item order, allowing captions on either side of a table."""
    fields = [source_fields(item) for item in items]

    # Standalone panel labels such as "a" also occur in file names and running prose.
    labels = {}
    for line in re.finditer(r"(?m)^[ \t]*(\(?[a-zA-Z]\)?[.]?)[ \t]*$", markdown):
        labels.setdefault(line[1], []).append(line.start(1))

    def locate(value, edge, reverse):
        if re.fullmatch(r"\(?[a-zA-Z]\)?[.]?", value):
            options = labels.get(value, [])
            if reverse:
                return next((x for x in reversed(options) if x + len(value) <= edge), -1)
            return next((x for x in options if x >= edge), -1)
        return markdown.rfind(value, 0, edge) if reverse else markdown.find(value, edge)

    def scan(groups, reverse):
        edge = len(markdown) if reverse else 0
        for group in groups:
            positions = {}
            bounds = [edge]
            for pointer, value in group:
                loc = locate(value, edge, reverse)
                positions[pointer] = loc
                if loc >= 0:
                    bounds.append(loc if reverse else loc + len(value))
            edge = min(bounds) if reverse else max(bounds)
            yield positions

    left = list(scan(fields, False))
    right = list(scan(reversed(fields), True))[::-1]
    result = []
    for group, early, late in zip(fields, left, right, strict=True):
        positions = []
        for pointer, value in group:
            offset = early[pointer]
            if offset < 0 or offset != late[pointer]:
                # Missing or out-of-order fields must never force a first-hit guess.
                start = locate(value, 0, False)
                offset = start if start == locate(value, len(markdown), True) else -1
            positions.append((pointer, offset))
        result.append(positions)
    return result


def _paper(record, db, inputs, budget, stats):
    pid = record["paper_id"]
    md = Path(record["md_path"]).resolve()
    pdf = next(Path(p).resolve() for p in record["paths"] if Path(p).is_file())
    if file_sha(pdf) != record["sha256"] or record["parse_status"] != "done":
        raise ValueError(f"invalid PDF binding for {pid}")
    lists = sorted(md.parent.glob("*_content_list.json"))
    if len({file_sha(f) for f in lists}) != 1:
        raise ValueError(f"missing or ambiguous content list for {pid}")
    cp = lists[0]
    inputs.update({str(f): file_sha(f) for f in [md, pdf, *lists]})
    markdown = md.read_text()
    data = json.loads(cp.read_bytes())
    base = dict(
        paper_id=pid,
        source=str(md),
        source_name=record.get("title") or pid,
        original_source=str(pdf),
        doi=record.get("doi"),
        screen_label=record["screen_label"],
        content_list_path=str(cp),
        content_list_sha256=inputs[str(cp)],
        source_sha256=record["sha256"],
        source_markdown_sha256=inputs[str(md)],
        retrieval_snapshot_schema=SCHEMA,
        source_transform="structured_v1",
    )
    sections = []
    body = {}
    headings = {}
    paths = {}
    references = {}
    offsets = markdown_offsets(data, markdown)
    seen_text = set()
    excluded = set()
    for i, item in enumerate(data):
        typ = item["type"]
        raw = _fields(item)
        if typ == "text" and item.get("text_level") and raw:
            level = int(item["text_level"])
            headings = {k: v for k, v in headings.items() if k < level}
            headings[level] = normalize(raw)
        sections.append(" / ".join(headings.values()))
        if typ == "text" and raw:
            stats["duplicate_text_items"] += int(raw in seen_text)
            seen_text.add(raw)
        if any(
            re.fullmatch(
                r"[\W\d_]*(?:references?|acknowledg(?:e)?ments?|bibliography|参考文献|致谢)[\W_]*",
                heading,
                re.I,
            )
            for heading in headings.values()
        ):
            excluded.add(i)
            stats["excluded_text_items"] += int(typ == "text" and bool(raw))
        elif typ == "text" and raw:
            body[i] = raw
            references[i] = refs(raw)
        if typ in {"chart", "image", "table"} and item.get("img_path"):
            path = (md.parent / item["img_path"]).resolve()
            if not path.is_relative_to(md.parent):
                raise ValueError(f"external image for {pid} block {i}")
            if path.is_file():
                paths[i] = str(path)
                inputs[str(path)] = file_sha(path)
            elif record.get("allow_missing_images"):
                stats["missing_image_files"] += 1
            else:
                raise ValueError(f"missing image for {pid} block {i}")
        if typ not in {"chart", "image", "equation", "text", "table"}:
            continue
        if type(item["page_idx"]) is not int or not 0 <= item["page_idx"] < record.get(
            "page_count", 10**6
        ):
            raise ValueError("invalid MinerU page")
        positions = offsets[i]
        stats["fields"] += len(positions)
        stats["unlocated_fields"] += sum(offset < 0 for _, offset in positions)
        stats["missing_image_paths"] += int(typ in {"image", "chart"} and i not in paths)
        stats["md_hits"] += sum(offset >= 0 for _, offset in positions)
        db.execute(
            "INSERT INTO blocks VALUES(?,?,?,?,?,?)",
            (pid, i, item["page_idx"] + 1, sections[i], canonical(item), canonical(positions)),
        )

    def parent(indices, kind, raw, related=()):
        identity = value_sha([pid, inputs[str(cp)], indices, kind, raw])
        db.execute(
            "INSERT INTO parents VALUES(?,?,?,?,?,?)",
            (identity, pid, kind, raw, canonical(indices), canonical(related)),
        )
        return identity

    def emit(indices, kind, raw, par, *, related=(), description=None, **extra):
        i = indices[0]
        section = sections[i]
        normalized, review = (
            reviewed_text(raw, normalize(raw), record["sha256"], record.get("reviews", {}))
            if kind == "text"
            else (normalize(raw), None)
        )
        text = normalized if description is None else description
        if review:
            extra["transcription"] = review
            stats["reviewed_chunks"] += 1
        prefix = section if section and budget.length(section) < 60 and section != text else ""
        embedding = "\n".join(filter(None, [prefix, text]))
        if budget.length(embedding) > budget.maximum:
            embedding = text
        if not embedding or budget.length(embedding) > budget.maximum:
            raise ValueError(f"{pid} item {i} {kind} does not fit ({budget.length(embedding)})")
        flags = review_flags(normalized if review else raw)
        if any(data[j].get("img_path") and j not in paths for j in indices):
            flags.append("missing_image")
        if extra.get("locator_only"):
            flags.append(f"oversized_{kind}")
        stats.update(flags)
        if any(offset < 0 for j in indices for _, offset in offsets[j]):
            flags.append("markdown_location_unresolved")
        metadata = dict(
            base,
            review_flags=flags,
            content_item_index=i,
            source_items=indices,
            page=data[i]["page_idx"] + 1,
            section=section,
            parent_id=par,
            modality=kind,
            raw_text=raw,
            normalized_text=normalized,
            related_items=list(related),
            chunk_text_sha256=_content_hash(embedding),
            **extra,
        )
        metadata["chunk_id"] = "structured:" + value_sha([par, indices, extra, embedding])
        return dict(page_content=embedding, metadata=metadata)

    # Make nonoverlapping paragraph parents, then pack short paragraphs within one parent.
    def pack(parts):
        indices = list(dict.fromkeys(x[0] for x in parts))
        par = parent(
            indices,
            "text",
            "\n".join(
                body[i][
                    min(p[1] for p in parts if p[0] == i) : max(p[2] for p in parts if p[0] == i)
                ]
                for i in indices
            ),
        )
        bundle = []

        def write(batch):
            return emit(
                [x[0] for x in batch],
                "text",
                "\n".join(x[3] for x in batch),
                par,
                spans=[list(x[:3]) for x in batch],
            )

        for part in parts:
            short = (
                budget.length(normalize("\n".join(x[3] for x in bundle))) < budget.minimum
                or budget.length(normalize(part[3])) < budget.minimum
            )
            limit = budget.maximum if short else budget.target
            if bundle and (
                budget.length(normalize("\n".join(x[3] for x in [*bundle, part]))) > limit
                or bundle[-1][0] == part[0]
            ):
                yield write(bundle)
                bundle = []
            bundle.append(part)
        if bundle:
            yield write(bundle)

    pending = []
    for i, raw in body.items():
        for a, b in chunks(raw, budget):
            part = (i, a, b, raw[a:b])
            if pending and (
                sections[pending[-1][0]] != sections[i]
                or budget.length(normalize("\n".join(x[3] for x in [*pending, part])))
                > budget.parent
            ):
                yield from pack(pending)
                pending = []
            pending.append(part)
    if pending:
        yield from pack(pending)

    def links(label, i):
        keys = refs(label)
        return sorted((j for j, s in references.items() if keys & s), key=lambda j: abs(j - i))

    for i, item in enumerate(data):
        raw = _fields(item)
        if i in excluded:
            continue
        if item["type"] == "equation" and raw:
            related = sorted(body, key=lambda j: abs(j - i))[:2]
            par = parent([i], "equation", raw, related)
            if budget.length(raw) > budget.maximum:
                yield emit([i], "equation", raw, par, related=related,
                           description=f"Equation in {pid}, page {item['page_idx'] + 1}, item {i}",
                           locator_only=True, numeric_use_allowed=False, measurement_eligible=False)
            else:
                yield emit([i], "equation", raw, par, description=raw, related=related)
        if item["type"] == "table":
            caption = "\n".join(v for k, v in source_fields(item) if k != "/table_body")
            related = links(caption, i)
            par = parent([i], "table", raw, related)
            if not item.get("table_body"):
                stats["tables_without_body"] += 1
                if i in paths:
                    panel = dict(
                        paper_id=pid,
                        panel_id=f"{pid}:table:{i}",
                        group_id=f"{pid}:table:{i}",
                        figure_id="",
                        image_path=paths[i],
                        image_sha256=inputs[paths[i]],
                        caption=caption,
                        priority="P0",
                        action="ocr_review",
                        numeric_use_allowed=False,
                        related_items=related,
                        page=item["page_idx"] + 1,
                        tags=["image_table"],
                    )
                    db.execute("INSERT INTO panels VALUES(?,?,?)", (pid, i, canonical(panel)))
                if caption:
                    yield emit(
                        [i],
                        "table",
                        caption,
                        par,
                        related=related,
                        table_row=0,
                        table_id=f"{pid}:table:{i}",
                        image_path=paths.get(i, ""),
                        data_origin="image_table_pending",
                        measurement_eligible=False,
                        numeric_use_allowed=False,
                    )
                continue
            try:
                structure = table_structure(item["table_body"])
            except ValueError as error:
                if not record.get("allow_table_review") or str(error) != "table has no identifiable data rows":
                    raise
                stats["tables_needing_review"] += 1
                for a, b in chunks(raw, budget):
                    yield emit(
                        [i], "table", raw[a:b], par, related=related, table_row=0,
                        table_id=f"{pid}:table:{i}", data_origin="table_needs_review",
                        measurement_eligible=False, numeric_use_allowed=False,
                    )
                continue
            lines = structure["lines"]
            origins = [
                row_origin(
                    structure["headers"],
                    values,
                    record["screen_label"],
                    caption=caption,
                    context=[body[j] for j in related],
                )
                for values in [None, *structure["rows"]]
            ]
            db.execute(
                "INSERT INTO table_structures VALUES(?,?,?)",
                (
                    pid,
                    i,
                    canonical(
                        dict(**structure, origins=origins, caption=caption, html=item["table_body"])
                    ),
                ),
            )
            for row, line in enumerate(lines):
                payload = "\n".join(filter(None, [caption, line]))
                pieces = [(0, len(payload))]
                if budget.length(normalize(payload)) > budget.maximum:
                    try:
                        pieces = list(chunks(payload, budget))
                    except ValueError as exc:
                        if str(exc) != "unsplittable token or formula exceeds budget":
                            raise
                        pieces = []
                for start, end in pieces or [(0, len(payload))]:
                    extra = {}
                    if not pieces:
                        extra.update(locator_only=True, description=f"Table {pid} item {i} row {row}")
                    elif len(pieces) > 1:
                        extra["table_span"] = [start, end]
                    yield emit(
                        [i],
                        "table",
                        payload[start:end],
                        par,
                        related=related,
                        table_row=row,
                        data_origin=origins[row],
                        table_method=table_method(caption, structure["headers"]),
                        table_fields=structure["row_fields"][row - 1] if row else [],
                        origin_context_items=related,
                        numeric_use_allowed=False,
                        measurement_eligible=False,
                        table_id=f"{pid}:table:{i}",
                        source_pointer="/table_body",
                        **extra,
                        image_path=paths.get(i, ""),
                    )
    for group in figure_groups(data):
        raw = "\n".join(_fields(data[j]) for j in group if _fields(data[j]))
        stats["figure_groups"] += 1
        stats["figure_items"] += len(group)
        label = next(
            (v for j in group for _, v in source_fields(data[j]) if _REF.match(v.strip())), ""
        )
        match = _REF.match(label.strip())
        related = links(match[0], group[-1]) if match else []
        priority, tags = figure_priority(label or raw)
        labeled = bool(raw and re.search(r"[A-Za-z]{3,}|[\u4e00-\u9fff]{2}", raw))
        group_id = f"{pid}:figure:{group[0]}"
        for j in group:
            action = "link_only" if labeled else "caption_review"
            if priority == "P2":
                action = "exclude"
            elif priority == "P0" and j in paths and match:
                action = "ocr_review" if "image_table" in tags else "vlm_review"
            panel = dict(
                paper_id=pid,
                panel_id=f"{pid}:panel:{j}",
                group_id=group_id,
                figure_id=match[0] if match else "",
                image_path=paths.get(j),
                image_sha256=inputs.get(paths.get(j)),
                page=data[j]["page_idx"] + 1,
                caption=raw,
                related_items=related,
                priority=priority,
                tags=tags,
                action=action,
                numeric_use_allowed=False,
                association="same_page_candidate",
            )
            db.execute("INSERT INTO panels VALUES(?,?,?)", (pid, j, canonical(panel)))
        if any(j in excluded for j in group):
            continue
        if not labeled:
            stats["unlabeled_groups"] += 1
            continue
        if priority == "P2":
            stats["excluded_logos"] += 1
            continue
        par = parent(group, "figure_caption", raw, related)
        for a, b in chunks(raw, budget):
            text = normalize(raw[a:b])
            if related:
                context = body[related[0]]
                for sentence in (
                    [context]
                    if budget.length(context) <= 128
                    else re.split(r"(?<!Fig\.)(?<=\.)\s+(?=[A-Z])", context)
                ):
                    if not refs(sentence) & refs(match[0]):
                        continue
                    expanded = text + "\nRelated text: " + normalize(sentence)
                    if budget.length(expanded) <= budget.maximum:
                        text = expanded
                    break
            yield emit(
                group,
                "figure_caption",
                raw[a:b],
                par,
                related=related,
                description=text,
                group_span=[a, b],
                image_paths=[paths[j] for j in group if j in paths],
                figure_id=match[0] if match else "",
                figure_group_id=f"{pid}:figure:{group[0]}",
                figure_group_caption=raw,
                association="same_page_candidate",
                visual_inference=False,
                figure_priority=priority,
                figure_types=tags,
                numeric_use_allowed=False,
                measurement_eligible=False,
            )


def build_snapshot(registry, out_dir, budget, *, bindings=None):
    """Write a new isolated directory. Only the final manifest marks a complete snapshot."""
    from contextlib import closing

    if not registry or len({r["paper_id"] for r in registry}) != len(registry):
        raise ValueError("empty or duplicate selection")
    out_dir.mkdir(parents=True, exist_ok=False)
    inputs = dict(bindings or {})
    stats = Counter()
    counts = Counter()
    per_paper = Counter()
    with (
        closing(sqlite3.connect(out_dir / "parents.sqlite3")) as db,
        (out_dir / "chunk_preview.jsonl").open("x") as stream,
    ):
        db.execute(
            "CREATE TABLE blocks(paper TEXT, item INTEGER, page INTEGER, section TEXT, raw_json TEXT, md_offsets TEXT, PRIMARY KEY(paper,item))"
        )
        db.execute(
            "CREATE TABLE parents(id TEXT PRIMARY KEY,paper TEXT,kind TEXT,raw TEXT,items TEXT,related TEXT)"
        )
        db.execute(
            "CREATE TABLE table_structures(paper TEXT,item INTEGER,payload TEXT,PRIMARY KEY(paper,item))"
        )
        db.execute(
            "CREATE TABLE panels(paper TEXT,item INTEGER,payload TEXT,PRIMARY KEY(paper,item))"
        )
        db.execute("""CREATE VIEW document_blocks AS SELECT *,
                    paper || '_B' || item AS block_id,
                    lag(item) OVER (PARTITION BY paper ORDER BY item) AS previous_item,
                    lead(item) OVER (PARTITION BY paper ORDER BY item) AS next_item FROM blocks""")
        for r in registry:
            if r.get("duplicate_of") or r["screen_label"] not in {
                "cathode_research",
                "cathode_computational",
                "review",
            }:
                raise ValueError("duplicate or ineligible source")
            for row in _paper(r, db, inputs, budget, stats):
                counts[row["metadata"]["modality"]] += 1
                per_paper[r["paper_id"]] += 1
                stream.write(canonical(row) + "\n")
            if not per_paper[r["paper_id"]]:
                raise ValueError("empty paper")
        db.commit()
        stats["parents"] = db.execute("SELECT count(*) FROM parents").fetchone()[0]
    report = dict(
        schema=SCHEMA,
        transform="structured_v1",
        indexed_papers=len(registry),
        chunks=sum(counts.values()),
        chunks_by_modality=counts,
        papers=per_paper,
        stats=stats,
        inputs_sha256=inputs,
        quality_certified=False,
        api_calls=0,
        token_limits=[budget.target, budget.maximum, budget.overlap, budget.parent],
        minimum_text_tokens=budget.minimum,
        implementation_sha256=file_sha(Path(__file__)),
        evidence_sha256=file_sha(Path(__file__).with_name("structured_evidence.py")),
        artifacts_sha256={p.name: file_sha(p) for p in out_dir.iterdir()},
    )
    (out_dir / "manifest.json").write_text(canonical(report) + "\n")
    return report
