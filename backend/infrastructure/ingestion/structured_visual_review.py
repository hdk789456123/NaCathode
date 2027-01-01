"""Optional review adapters. Inference must be provided by the caller and stays out of ingestion."""

from __future__ import annotations

from pathlib import Path

from .retrieval_corpus import file_sha
from .structured_corpus import table_structure
from .structured_evidence import describe_panel


async def visual_note(panel, describer):
    """Adapt a validated FigureRecord for the isolated panel index, retaining the audit record."""
    result = await describe_panel(panel, describer)
    return {
        **result,
        "source": "vlm",
        "image_sha256": result["record"]["image_sha256"],
        "panel_label": None,
    }


def recover_image_table(panel, recognize_table):
    """Require a layout-aware OCR engine returning HTML. Plain OCR cannot determine cell roles."""
    if panel["action"] != "ocr_review":
        raise ValueError("expected an image table")
    path = Path(panel["image_path"])
    if file_sha(path) != panel["image_sha256"]:
        raise ValueError("image changed")
    html = recognize_table(path)
    if not isinstance(html, str) or file_sha(path) != panel["image_sha256"]:
        raise ValueError("unbound OCR output")
    structure = table_structure(html)
    return {
        "panel_id": panel["panel_id"],
        "image_sha256": panel["image_sha256"],
        "html": html,
        "structure": structure,
        "verification": "requires_source_review",
        "numeric_use_allowed": False,
        "measurement_eligible": False,
    }


async def describe_selected(panel, *, backend, model):
    """Bind a single selected image to the project's FigureDescriber."""
    from .llm_extraction.figures import FigureDescriber

    return await visual_note(panel, FigureDescriber(backend, model=model, single_attempt=True))


def grid_html(words):
    """Simple aligned tables only. Preserve blank cells and reject uncertain geometry."""
    from html import escape
    from statistics import median

    if not words:
        raise ValueError("empty OCR result")
    height = median(w[3] for w in words)
    lines = []
    for left, top, width, h, word in sorted(words, key=lambda w: w[1] + w[3] / 2):
        center = top + h / 2
        if not lines or center - lines[-1][0] > height * 0.65:
            lines.append((center, []))
        lines[-1][1].append((left, width, word))
    if len(lines) < 2:
        raise ValueError("missing table rows")
    groups = []
    for _, line in lines:
        cells = []
        for x, w, text in sorted(line):
            if cells and x - cells[-1][1] < height * 1.5:
                cells[-1][1] = x + w
                cells[-1][2] += " " + text
            else:
                cells.append([x, x + w, text])
        groups.append(cells)
    anchors = max(groups, key=len)
    if len(anchors) < 2 or len(groups[0]) != len(anchors):
        raise ValueError("review complex OCR header manually")
    rows = []
    for index, group in enumerate(groups):
        values = [""] * len(anchors)
        for x, end, text in group:
            col = min(range(len(anchors)), key=lambda j: abs(anchors[j][0] - x))
            if values[col] or abs(anchors[col][0] - x) > max(2 * height, (end - x) / 2):
                raise ValueError("ambiguous OCR column")
            values[col] = text
        tag = "td" if index else "th"
        rows.append("<tr>" + "".join(f"<{tag}>{escape(v)}</{tag}>" for v in values) + "</tr>")
    return "<table>" + "".join(rows) + "</table>"


def local_table_words(path):
    """Run the local Tesseract binary, retaining word coordinates for layout."""
    import csv
    import io
    import subprocess

    output = subprocess.run(
        ["tesseract", str(path.resolve()), "stdout", "--psm", "6", "tsv"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    words = [
        (int(w["left"]), int(w["top"]), int(w["width"]), int(w["height"]), w["text"].strip())
        for w in csv.DictReader(io.StringIO(output.stdout), delimiter="\t", quoting=csv.QUOTE_NONE)
        if w["level"] == "5" and w["text"].strip()
    ]
    return words


def local_table_ocr(path):
    return grid_html(local_table_words(path))


def numeric_crosscheck(rows, words):
    """Compare whole numeric tokens only. A match does not validate the cell's location."""
    import re
    from collections import Counter, defaultdict

    def clean(value):
        return value.strip().replace("−", "-")

    boxes = defaultdict(list)
    for x, y, w, h, token in words:
        boxes[clean(token)].append([x, y, w, h])
    cells = [
        (i, j, clean(value))
        for i, row in enumerate(rows, 1)
        for j, value in enumerate(row, 1)
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?%?", clean(value))
    ]
    counts = Counter(v for _, _, v in cells)
    results = []
    for i, j, v in cells:
        matches = boxes[v]
        unique = len(matches) == counts[v] == 1
        results.append(
            dict(
                row=i,
                column=j,
                value=v,
                bbox=matches[0] if unique else None,
                status="unique_token" if unique else "ambiguous" if matches else "missing",
                measurement_eligible=False,
                numeric_use_allowed=False,
            )
        )
    return results
