"""Page-bound PDF table cells and optional local OCR for visual review."""

import csv
import hashlib
import io
import re
import subprocess
from decimal import Decimal
from pathlib import Path

from .grounding import _normalized, measurement_values
from .measurement_checks import _SENTENCE, _mentions
from .schemas import TableEvidence

_NUMBER = r"\d+(?:\.\d+)?"
# The table reader supports an explicitly named final diffusion column only.
# Both a signed power in the header and a signed power in each cell occur.
_HEADER = re.compile(
    r"\bD\s*Na\+?\s*\(\s*(?:[×x]\s*10\s*\^?\s*[−-]\s*(?P<exp>\d{1,2})\s*)?"
    r"cm[²2]\s*(?:[·⋅]?\s*s\s*[−-]\s*1|/s)\s*\)"
)
_ROW = re.compile(
    rf"(?P<label>[A-Za-z][\w./+-]*)[ \t]+(?P<others>(?:{_NUMBER}[ \t]+){{1,20}})"
    rf"(?P<cell>{_NUMBER}(?:\s*[×x]\s*10\s*\^?\s*[−-]\s*(?P<exp>\d{{1,2}}))?)"
)
_TABLE = re.compile(r"(?im)^(Table\s+S?\d+)\b")
_FIGURE = re.compile(r"\b(?:Figure|Fig\.)\s+S?\d+\b", re.I)


def table_cells(text, box):
    """Bind a rectangular block to its header using PDF character coordinates."""
    cells = []
    tables = list(_TABLE.finditer(text))
    for idx, table in enumerate(tables):
        end = tables[idx + 1].start() if idx + 1 < len(tables) else len(text)
        headers = list(_HEADER.finditer(text, table.end(), min(end, table.end() + 800)))
        if len(headers) != 1:
            continue
        header = headers[0]
        if not re.search(
            r"\b(?:sample|cathode|material)s?\b", text[table.end() : header.start()], re.I
        ):
            continue
        x, y, _, _ = box(header.start())
        right = max(box(i)[2] for i in range(header.start(), header.end()) if not text[i].isspace())
        rows = []
        for line in re.finditer(r"[^\r\n]+", text[header.end() : end]):
            content = line[0].strip()
            m = _ROW.fullmatch(content)
            if not m:
                if rows or line.start() > 120 or re.search(r"\d", content):
                    break
                continue
            start = header.end() + line.start() + line[0].index(content)
            label_x, label_y, _, _ = box(start)
            cx, cy, _, top = box(start + m.start("cell"))
            previous_x = box(start + m.start("others") + len(m["others"].rstrip()) - 1)[2]
            columns = len(m["others"].split()) + 2
            if not (
                (header["exp"] is None) != (m["exp"] is None)
                and label_x < previous_x < x <= cx <= right
                and 0 < y - cy <= 200
                and abs(label_y - cy) <= (top - cy) * 0.6
                and (
                    not rows
                    or (
                        columns == rows[0]["column"]
                        and cy < rows[-1]["y"]
                        and abs(cx - rows[0]["x"]) < 10
                    )
                )
            ):
                rows = []
                break
            mantissa = Decimal(re.match(_NUMBER, m["cell"])[0])
            exp = int(header["exp"] or m["exp"])
            rows.append(
                dict(
                    table_id=table[1],
                    header=" ".join(header[0].split()),
                    row=content,
                    column=columns,
                    cell=m["cell"],
                    sample=m["label"],
                    value=mantissa.scaleb(-exp),
                    x=cx,
                    y=cy,
                )
            )
        if len(rows) >= 2 and len({r["sample"] for r in rows}) == len(rows):
            cells.extend(rows)
    return cells


def match_table(record, page, cells):
    if (
        record.property != "diffusion_coefficient"
        or record.unit != "cm2/s"
        or record.plausibility
        or record.evidence_page != page.index
        or record.paper_id != page.paper_id
        or not record.evidence_quote
    ):
        return None
    candidates = []
    for cell in cells:
        if cell["sample"] != record.material_mention or cell["value"] != Decimal(str(record.value)):
            continue
        quote = _normalized(record.evidence_quote)
        named = re.findall(r"\bTable\s+S?\d+\b", quote, re.I)
        if named and [n.lower() for n in named] != [cell["table_id"].lower()]:
            continue
        if not _mentions(quote, {cell["sample"]}):
            continue
        if not (
            re.sub(r"\s+", " ", quote) == _normalized(cell["row"])
            or (named and re.search(r"(?<![\d.])" + re.escape(cell["cell"]) + r"(?![\d.])", quote))
        ):
            continue
        if page.text.count(cell["row"]) != 1 or page.text.count(cell["header"]) != 1:
            continue
        candidates.append(TableEvidence(**{k: cell[k] for k in TableEvidence.model_fields}))
    return candidates[0] if len(candidates) == 1 else None


def ocr_tokens(image):
    """OCR is a review aid. Never promote an OCR match to a measurement."""
    image.thumbnail((2800, 2800))
    data = io.BytesIO()
    image.save(data, "PNG")
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "11", "tsv"],
        input=data.getvalue(),
        capture_output=True,
        check=True,
        timeout=20,
    )
    rows = csv.DictReader(
        io.StringIO(result.stdout.decode()), delimiter="\t", quoting=csv.QUOTE_NONE
    )
    return [
        dict(text=w["text"], bbox=[int(w[k]) for k in ("left", "top", "width", "height")])
        for w in rows
        if w["level"] == "5" and w["text"].strip()
    ]


def visual_review(record, page, images):
    """Keep actual image coordinates and the located caption separate from inferred labels."""
    caption = record.evidence_quote
    located = len(caption) >= 12 and page.text.count(caption) == 1
    figure = None
    if located:
        prefix = page.text[: page.text.index(caption)]
        tags = list(_FIGURE.finditer(prefix))
        if tags and len(prefix) - tags[-1].end() < 600:
            figure = tags[-1][0]
    panel = re.match(r"^\(([a-z])\)\s+", caption, re.I) if located and figure else None
    support = []
    for image in images:
        for word in image["tokens"]:
            match = re.fullmatch(r"(\d+(?:\.\d+)?)(%?)", word["text"].strip("[]()"))
            if (
                match
                and Decimal(match[1]) == Decimal(str(record.value))
                and (bool(match[2]) == (record.unit == "%"))
            ):
                support.append({**word, **{k: v for k, v in image.items() if k != "tokens"}})
    return dict(
        page=page.index,
        chunk_id=page.chunk_id,
        figure_id=figure,
        caption=caption if located else None,
        panel_label=panel[1] if panel else None,
        numeric_use_allowed=False,
        status="review_required" if images else "no_ocr",
        matches=support,
    )


def body_restatement(record, page, names):
    """A plotted value may also be explicitly reported in a continuous body sentence."""
    if (
        record.property != "specific_capacity"
        or record.unit != "mAh/g"
        or not record.material_mention
    ):
        return None
    matches = []
    for sentence in _SENTENCE.split(page.text):
        if (
            len(sentence) > 500
            or re.search(r"\b(?:full|half)[ -]?cells?\b", sentence, re.I)
            and record.cell_type == "unknown"
        ):
            continue
        if re.search(
            r"\b(?:not|never|without|theoretical|calculated|literature|predicted|estimated|reported by|previously|approximately|about|compared|respectively)\b",
            sentence,
            re.I,
        ):
            continue
        # A trailing comparison may mention a different material without a second value.
        # Retain only the continuous statement ending before the comparison.
        sentence = re.split(
            r",\s+(?:surpassing|exceeding|outperforming)\b", sentence, maxsplit=1, flags=re.I
        )[0].strip()
        label = re.search(r"\b(?:reversible|discharge) (?:specific )?capacity\b", sentence, re.I)
        if not label:
            continue
        labels = _mentions(sentence, set(names) | {record.material_mention})
        amounts = measurement_values(_normalized(sentence), record.property)
        if (
            len(amounts) == 1
            and amounts[0].value == record.value
            and [m[0] for m in labels] == [record.material_mention]
            and labels[0].end() <= label.start()
            and label.end() <= amounts[0].start
        ):
            matches.append(sentence)
    return matches[0] if len(matches) == 1 else None


class PDFLayout:
    """Read only the requested original pages, grouped within one extraction run."""

    def __init__(self, path: Path, digest: str):
        self.path = path
        self.digest = digest
        self.cache = {}

    def read(self, page, kind):
        import pypdfium2 as pdf

        if page.chunk_id != f"pdf:{self.digest}:page:{page.index}" or page.index < 1:
            raise ValueError("PDF layout does not match page")
        key = (page.index, kind)
        if key in self.cache:
            return self.cache[key]
        raw = self.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.digest:
            raise ValueError("PDF layout source changed")
        doc = pdf.PdfDocument(raw)
        try:
            p = doc[page.index - 1]
            if kind == "table":
                text = p.get_textpage()
                content = text.get_text_range()
                rows = (
                    table_cells(content, text.get_charbox)
                    if len(content) == text.count_chars()
                    else []
                )
                text.close()
            else:
                rows = []
                attempts = 0
                for obj in p.get_objects(filter=[pdf.raw.FPDF_PAGEOBJ_IMAGE]):
                    w, h = obj.get_px_size()
                    if min(w, h) < 180 or w * h > 16_000_000:
                        continue
                    if attempts >= 12:
                        break
                    attempts += 1
                    try:
                        image = obj.get_bitmap().to_pil().convert("RGB")
                        tokens = ocr_tokens(image)
                    except FileNotFoundError:
                        break
                    except (OSError, subprocess.SubprocessError, pdf.PdfiumError):
                        continue
                    rows.append(
                        dict(
                            pdf_bbox=list(obj.get_bounds()),
                            size=list(image.size),
                            image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                            tokens=tokens,
                        )
                    )
            self.cache[key] = rows
            return rows
        finally:
            doc.close()
