"""Build local, paper-disjoint text extraction SFT candidates from the PDF v6 release."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from backend.domain.measurement_prompt import SYSTEM as SYSTEM
from backend.domain.measurement_prompt import messages as prompt_messages
from scripts.prepare_lora_data import _check_destination, _dataset_registration

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "training/lora/data_pdf_v6"
POOL = ROOT / "outputs/eval/v1.3/inputs/P0/pools.csv"
GOLD = ROOT / "data/gold/papers.csv"
PROFILE = ROOT / "config/retrieval-full.json"
SOURCE = "llm:qwen3.7-plus:extract_pdf_v3"
# Tight local task: a single unambiguous value with printed units and an explicit sample.
UNITS = {
    "specific_capacity": ("mAh/g", r"m\s*a\s*h\s*(?:/\s*g|g\s*-\s*1)"),
    "capacity_retention": ("%", "%"),
    "initial_coulombic_efficiency": ("%", "%"),
    "average_voltage": ("V", r"v(?![a-z])"),
    "energy_density": ("Wh/kg", r"w\s*h\s*(?:/\s*kg|kg\s*-\s*1)"),
}
NUMBER = r"(?<![\d.,+\-])(\d+(?:\.\d+)?)"
EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def checked(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Input changed: {path.name}")
    return path


def compact(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def eligible(rows, excluded):
    # Drop *all* copies of an ambiguous source, even when they are in different pools.
    fields = ("cluster", "pdf_sha256", "title_key", "doi_key")
    counts = {k: Counter(r[k] for r in rows) for k in fields}
    if len({r["paper_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate paper ID")
    return {
        r["paper_id"]: r
        for r in rows
        if r["pool"] == "reserve"
        and r["paper_id"] not in excluded
        and all(r[k] and r[k] != EMPTY_SHA and counts[k][r[k]] == 1 for k in fields)
    }


DASHES = str.maketrans("−–‐‑", "----")


def normal(text):
    return unicodedata.normalize("NFKC", text).translate(DASHES)


def key(text):
    return re.sub(r"[\s$\\^_{}·]", "", normal(text))


def locate(text, quote):
    """Return the actual indexed substring, never a teacher-generated input."""
    if not quote:
        return None
    if quote in text:
        return quote
    positions = []
    parts = []
    for pos, char in enumerate(text):
        part = key(char)
        if part:
            positions.extend([pos] * len(part))
            parts.append(part)
    needle = key(quote)
    start = "".join(parts).find(needle)
    if start < 0 or not needle:
        return None
    return text[positions[start] : positions[start + len(needle) - 1] + 1]


def observation(r, excerpt):
    prop = r["property"]
    if prop not in UNITS or r["unit"] != UNITS[prop][0]:
        return None
    label = r["material_mention"].strip()
    if len(label) < 2 or not re.search(r"[a-zA-Z]", label):
        return None
    if not re.search(r"(?<![\w@/-])" + re.escape(label) + r"(?![\w@/-])", excerpt):
        return None
    if type(r["value"]) not in (int, float) or not math.isfinite(r["value"]):
        return None
    if re.search(
        r"respectively|\b(?:versus|vs\.)|<\||https?://|[\w.]+@[\w.]+\.[a-z]{2,}", excerpt, re.I
    ):
        return None
    # A bare percentage cannot identify retention vs. coulombic efficiency.
    if prop == "capacity_retention" and (
        not re.search(r"retention|retain|maintain|remain|preserv|sustain|kept", excerpt, re.I)
        or re.search(r"coulombic|efficiency|\bICE\b", excerpt, re.I)
    ):
        return None
    if prop == "initial_coulombic_efficiency" and not (
        re.search(r"\bICE\b", excerpt)
        or re.search(r"initial|first|1st", excerpt, re.I)
        and re.search(r"efficien|\bCE\b", excerpt, re.I)
    ):
        return None
    if prop == "average_voltage" and not re.search(r"averag|mean voltage", excerpt, re.I):
        return None
    text = re.sub(r"[$\\^_{}·]", "", normal(excerpt))
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    pattern = UNITS[prop][1]
    values = re.findall(NUMBER + r"\s*" + pattern, text, re.I)
    if len(values) != 1 or float(values[0]) != r["value"]:
        return None
    record = {"material_mention": label, "property": prop, "value": r["value"], "unit": r["unit"]}
    if re.search(r"\bC\s*/\s*\d|\d\s*(?:-|to)\s*\d+\.?\d*\s*" + pattern, text, re.I):
        return None
    for field, suffix in [("c_rate", r"\s*C\b"), ("cycle_number", r"(?:st|nd|rd|th)?\s+cycles?\b")]:
        printed = {
            float(v)
            for v in re.findall(NUMBER + suffix, text, re.I if field == "cycle_number" else 0)
        }
        if printed and printed != {r.get(field)}:
            return None
        record[field] = r.get(field) if printed else None
    return record


def example(excerpt, prop, records):
    messages = [
        *prompt_messages(excerpt, prop),
        {"role": "assistant", "content": compact({"measurements": records})},
    ]
    # UTF-8 bytes provide a conservative upper bound for byte-level BPE with template headroom.
    if sum(len(m["content"].encode()) for m in messages) > 4096:
        raise ValueError("Example exceeds byte budget")
    return {"messages": messages}


def sources():
    profile = json.loads(PROFILE.read_bytes())
    graph = ROOT / profile["graph"]
    corpus = (ROOT / profile["index"]).parent / "corpus"
    gm = json.loads(checked(graph / "manifest.json", profile["graph_manifest_sha256"]).read_bytes())
    cm = json.loads(
        checked(corpus / "manifest.json", gm["structured_manifest_sha256"]).read_bytes()
    )
    if (
        gm["postprocess_version"] != "r2_pdf_direct_v6"
        or gm["index_manifest_sha256"] != profile["index_manifest_sha256"]
    ):
        raise ValueError("Expected the matching PDF v6 graph and corpus")
    hashes = {
        POOL: json.loads(POOL.with_name("freeze.json").read_bytes())["pool_sha256"],
        GOLD: "875b9ff7f0e2ccd8123b2826316183fd69de5f8a9a98940ced08945e5a6d1914",
        graph / "nodes.jsonl": gm["output_sha256"]["nodes.jsonl"],
        corpus / "chunk_preview.jsonl": cm["artifacts_sha256"]["chunk_preview.jsonl"],
    }
    for path, sha in hashes.items():
        checked(path, sha)
    with POOL.open() as f, GOLD.open() as g:
        excluded = {r["paper_id"] for r in csv.DictReader(g)} | set(gm["excluded"])
        papers = eligible(list(csv.DictReader(f)), excluded)
    return (
        papers,
        graph / "nodes.jsonl",
        corpus / "chunk_preview.jsonl",
        {str(k.relative_to(ROOT)): v for k, v in hashes.items()},
    )


def collect(papers, nodes, chunks):
    groups = defaultdict(list)
    stats = Counter()
    with nodes.open() as f:
        for node in map(json.loads, f):
            p = node.get("paper_id")
            if (
                node["_label"] != "Measurement"
                or p not in papers
                or node["data_origin"] != "pdf_model"
            ):
                continue
            raw = node["source_record_json"]
            r = json.loads(raw)
            page = r["evidence_page"]
            sha = papers[p]["pdf_sha256"]
            if (
                r["paper_id"] != p
                or digest(raw) != node["source_record_sha256"]
                or r["chunk_id"] != f"pdf:{sha}:page:{page}"
            ):
                raise ValueError(f"Source binding mismatch: {p}")
            if r["source"] == SOURCE:
                stats["source_records"] += 1
                quote = r["evidence_quote"].strip()
                groups[p, page, quote, r["property"]].append((node["id"], digest(raw), r))
    pages = defaultdict(list)
    wanted = {(p, page) for p, page, _, _ in groups}
    with chunks.open() as f:
        for chunk in map(json.loads, f):
            m = chunk["metadata"]
            p, page = m["paper_id"], m["page"]
            if (p, page) not in wanted:
                continue
            if m["source_sha256"] != papers[p]["pdf_sha256"]:
                raise ValueError(f"Corpus PDF mismatch: {p}")
            pages[p, page].append((m["chunk_id"], chunk["page_content"]))
    candidates = defaultdict(list)
    for (p, page, quote, prop), group in groups.items():
        if len(group) != 1 or prop not in UNITS or not 32 <= len(quote) <= 850:
            stats["outside_task_or_ambiguous"] += len(group)
            continue
        mid, sha, r = group[0]
        if observation(r, quote) is None:
            stats["not_explicit"] += 1
            continue
        for cid, text in pages[p, page]:
            excerpt = locate(text, quote)
            if not excerpt:
                continue
            record = observation(r, excerpt)
            if not record or len(excerpt.encode()) > 2200:
                continue
            meta = dict(
                paper_id=p,
                page=page,
                source_sha256=papers[p]["pdf_sha256"],
                measurement_id=mid,
                source_record_sha256=sha,
                chunk_id=cid,
                excerpt_sha256=digest(excerpt),
            )
            candidates[key(excerpt).casefold()].append((excerpt, record, meta))
            break
        else:
            stats["no_usable_same_page_span"] += 1
    by_paper = defaultdict(list)
    for items in candidates.values():
        if len(items) != 1:
            stats["repeated_excerpt"] += len(items)
            continue
        excerpt, record, meta = items[0]
        by_paper[meta["paper_id"]].append((excerpt, record, meta))
    return by_paper, stats


def partition(papers, ids):
    ordered = sorted(ids, key=lambda p: digest("nacathode-v1:" + papers[p]["pdf_sha256"]))
    if len(ordered) < 2:
        raise ValueError("At least two independent papers are required")
    cut = max(1, round(len(ordered) * 0.1))
    return {"train": ordered[cut:], "val": ordered[:cut]}


def absent_property(excerpt, prop):
    # Pair a subset with a different query only when the necessary unit is absent.
    # No synthetic values, rewritten quotes, or claims that a whole paper lacks data.
    text = key(excerpt).casefold()
    if (
        prop == "specific_capacity"
        and "%" not in text
        and "percent" not in text
        and "retention" not in text
    ):
        return "capacity_retention"
    if prop == "capacity_retention" and not re.search(r"ah|ampere|capacityof\d", text):
        return "specific_capacity"
    return None


def build(destination):
    _check_destination(destination)
    papers, nodes, chunks, hashes = sources()
    rows, stats = collect(papers, nodes, chunks)
    splits = partition(papers, rows)
    summary = dict(
        task="excerpt_measurement_v1",
        teacher=SOURCE,
        pool="reserve",
        artifact_status="candidate_only",
        quality_certified=False,
        eligible_sources=len(papers),
        filters=dict(stats),
        inputs=hashes,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp)
        info = {}
        for split, ids in splits.items():
            pairs = []
            props = Counter()
            negatives = []
            for p in ids:
                for excerpt, record, meta in rows[p]:
                    prop = record["property"]
                    pairs.append((example(excerpt, prop, [record]), dict(meta, kind="positive")))
                    props[prop] += 1
                    other = absent_property(excerpt, prop)
                    if other:
                        negatives.append((example(excerpt, other, []), dict(meta, kind="absent")))
            rng = random.Random(42)
            rng.shuffle(negatives)
            pairs.extend(negatives[: len(pairs) // 6])
            rng.shuffle(pairs)
            for i, (sample, meta) in enumerate(pairs, 1):
                meta.update(line=i, sha256=digest(compact(sample)))
            for suffix, col in [(".jsonl", 0), (".sources.jsonl", 1)]:
                (out / (split + suffix)).write_text(
                    "".join(compact(pair[col]) + "\n" for pair in pairs)
                )
            info["sib_extract" + ("_val" if split == "val" else "")] = _dataset_registration(
                split + ".jsonl"
            )
            summary[split] = dict(
                examples=len(pairs),
                papers=len(ids),
                positives=sum(props.values()),
                absent=len(pairs) - sum(props.values()),
                properties=dict(props),
            )
        for name, data in [
            ("split_manifest", splits),
            ("dataset_info", info),
            ("data_summary", summary),
        ]:
            (out / (name + ".json")).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
        (out / "file_manifest.json").write_text(json.dumps(files, indent=2, sort_keys=True) + "\n")
        _check_destination(destination)
        out.rename(destination)
    return summary


def verify(destination):
    """Recreate candidates from pinned sources and compare all files, including provenance."""
    with tempfile.TemporaryDirectory() as tmp:
        replay = Path(tmp) / "replay"
        summary = build(replay)
        if {p.name for p in destination.iterdir()} != {p.name for p in replay.iterdir()}:
            raise ValueError("Unexpected or missing dataset files")
        for expected in replay.iterdir():
            path = destination / expected.name
            if path.is_symlink() or path.read_bytes() != expected.read_bytes():
                raise ValueError(f"Dataset mismatch: {expected.name}")
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--verify", action="store_true", help="Rebuild in isolation and compare")
    args = parser.parse_args()
    print(json.dumps((verify if args.verify else build)(args.out), indent=2))
