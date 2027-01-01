"""Build a blinded PDF evidence queue from the sealed B source list, without model data."""

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pypdfium2 as pdfium

BASE = Path("outputs/stage3-v6")
BLIND = BASE / "independent-B"
NUM = r"(?<![\d.])(?:\d+(?:\.\d+)?|\.\d+)(?:\s*(?:×|x|·)\s*10\s*[-+]\s*\d+|[eE][-+]?\d+)?"
PER = r"\s*(?:/|[·⋅.]|\s)*\s*"
PATTERNS = {
    "specific_capacity": rf"({NUM})\s*(mA\s*h{PER}g\s*(?:[-]\s*1)?)\b",
    "energy_density": rf"({NUM})\s*(W\s*h{PER}kg\s*(?:[-]\s*1)?)\b",
    "diffusion_coefficient": rf"({NUM})\s*(cm\s*2{PER}s\s*(?:[-]\s*1)?)\b",
    "average_voltage": rf"({NUM})\s*(V)\b",
    "percent": rf"({NUM})\s*(%)",
}
REGEX = {k: re.compile(v, re.I) for k, v in PATTERNS.items()}
HINTS = {
    "current_density_mA_g": rf"{NUM}\s*(?:mA|A){PER}g(?:\s*-\s*1)?\b",
    "c_rate": rf"{NUM}\s*C\b",
    "cycle_number": r"\b\d+(?:st|nd|rd|th)?\s*(?:charge.discharge\s*)?cycles?\b",
    "temperature_C": r"[-+]?\d+(?:\.\d+)?\s*°\s*C\b",
    "voltage_window": r"\d+(?:\.\d+)?\s*(?:V\s*)?(?:-|to|~)\s*\d+(?:\.\d+)?\s*V\b",
}
HINTS = {k: re.compile(v, re.I) for k, v in HINTS.items()}
UNITS = dict(
    specific_capacity="mAh/g",
    energy_density="Wh/kg",
    diffusion_coefficient="cm2/s",
    average_voltage="V",
    capacity_retention="%",
    initial_coulombic_efficiency="%",
)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalize(text):
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"[‐‑‒–—−﹣]", "-", text)
    return " ".join(text.split())


def candidates(text):
    found = []
    for key, pattern in REGEX.items():
        for match in pattern.finditer(text):
            prop = key
            start, end = match.span()
            area = text[max(0, start - 130) : end + 105]
            if key == "percent":
                retention = re.search(
                    r"ret(?:ain|ention)|maintain|after\s+\d+.{0,18}cycle|remain", area, re.I
                )
                ce = re.search(
                    r"\bICE\b|(?:initial|first).{0,45}(?:coulombic|efficien)|coulombic.{0,40}(?:initial|first)",
                    area,
                    re.I,
                )
                if not (retention or ce):
                    continue
                prop = (
                    "initial_coulombic_efficiency" if ce and not retention else "capacity_retention"
                )
            if key == "average_voltage" and not re.search(
                r"(mean|average|avg\.?|midpoint)", area, re.I
            ):
                continue
            flags = []
            if key == "percent" and ce and retention:
                flags.append("percent_type_ambiguous")
            if re.search(r"theoret|calculated capacity|predicted", area, re.I):
                flags.append("possible_theory")
            if re.search(r"previous|literature|reported by|et al\.|ref\.", area, re.I):
                flags.append("possible_other_study")
            if re.search(r"anode|negative electrode", area, re.I):
                flags.append("check_electrode")
            if re.search(r"[-~]\s*$", text[max(0, start - 5) : start]):
                flags.append("check_range_or_sign")
            if re.search(r"Fig\.|Table|Scheme", area, re.I):
                flags.append("check_figure_or_table")
            value = re.sub(r"\s+", "", match.group(1))
            value = re.sub(r"[×x·]10(?=[+-])", "e", value)
            try:
                value = float(value)
            except ValueError:
                value = None
            if value is not None and not (0 <= value < 1e10):
                value = None
            if (
                value is None
                or (key == "percent" and value > 100)
                or (key == "average_voltage" and value > 10)
            ):
                flags.append("check_number")
            hints = {
                f: list(dict.fromkeys(p.group() for p in rx.finditer(area)))
                for f, rx in HINTS.items()
            }
            hints = {k: v for k, v in hints.items() if v}
            found.append(
                dict(
                    offset=start,
                    property=prop,
                    raw=match.group(),
                    value=value,
                    unit=UNITS[prop],
                    passage=text[max(0, start - 215) : end + 150],
                    nearby_only=hints,
                    flags=flags,
                )
            )
    return sorted(found, key=lambda x: x["offset"])


def scan(dest):
    seal = json.loads((BLIND / "preflight.json").read_bytes())
    for name, h in seal["inputs"].items():
        if sha(BLIND / name) != h:
            raise ValueError("changed packet")
    with (BLIND / "papers.csv").open(encoding="utf-8-sig") as f:
        meta = {x["paper_id"]: x for x in csv.DictReader(f)}
    sources = json.loads((BLIND / "sources.json").read_bytes())
    if len(meta) != len(sources) or len(meta) != 100:
        raise ValueError("roster mismatch")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    pages = []
    rows = []
    for source in sources:
        pid = source["paper_id"]
        path = Path(source["pdf_path"])
        if source["checks"] or sha(path) != meta[pid]["pdf_sha256"]:
            raise ValueError("source mismatch")
        with pdfium.PdfDocument(path) as pdf:
            if len(pdf) != int(meta[pid]["page_count"]):
                raise ValueError("physical page count mismatch")
            for i in range(len(pdf)):
                p = pdf[i]
                try:
                    obj = p.get_textpage()
                    try:
                        txt = normalize(obj.get_text_bounded())
                    finally:
                        obj.close()
                finally:
                    p.close()
                hits = candidates(txt)
                priority = []
                if len(txt) < 300:
                    priority.append("short_text")
                if re.search(r"Fig(?:ure)?\.?\s*\d|Table\s+[IVX\d]", txt, re.I):
                    priority.append("figure_or_table")
                if not hits:
                    priority.append("no_candidate")
                pages.append(
                    dict(
                        paper_id=pid,
                        physical_page=i + 1,
                        text_chars=len(txt),
                        candidates=len(hits),
                        flags=priority,
                        reviewed=False,
                    )
                )
                for n, item in enumerate(hits):
                    rows.append(
                        dict(paper_id=pid, page=i + 1, id=f"{pid}-{i + 1:03}-{n + 1:03}", **item)
                    )
    for name, collection in [("pages", pages), ("candidates", rows)]:
        with (dest / (name + ".jsonl")).open("x") as f:
            for obj in collection:
                f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
    stats = dict(
        scope="blind_location_only",
        papers=len(meta),
        pages=len(pages),
        pages_with_candidates=sum(bool(p["candidates"]) for p in pages),
        flagged_pages=Counter(v for p in pages for v in p["flags"]),
        papers_with_candidates=len(set(r["paper_id"] for r in rows)),
        mentions=len(rows),
        properties=Counter(r["property"] for r in rows),
        source_binding=seal["roster_binding"],
        code_sha256=sha(Path(__file__)),
        outputs={p.name: sha(p) for p in dest.iterdir()},
        reviewed=0,
        scored=0,
    )
    (dest / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    scan(BASE / "blind-locations")
