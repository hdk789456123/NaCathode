"""Prepare paper-disjoint, text-only multi-measurement SFT candidates offline."""

from __future__ import annotations

import argparse
import json
import random
import re
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from scripts.prepare_nacathode_sft import (
    SOURCE,
    UNITS,
    absent_property,
    checked,
    compact,
    digest,
    example,
    key,
    normal,
    sources,
)
from scripts.sft_comparison import check, valid
from scripts.sft_generalization import SFT

BASE = Path("outputs/training/nacathode-generalization-v1")
DEST = Path("outputs/training/nacathode-sft-14b-v2/data")
CAP, RET, ICE, VOLT, ENERGY = UNITS
GOAL = dict(simple=500, multi=450, rates=400, distractor=250, long=200, absent=200)
RET_WORD = re.compile(r"retention|retain|maintain|remain|preserv|sustain|kept|holds?\b", re.I)
EFF = re.compile(r"coulomb|efficien|\b(?:CE|ICE)s?\b", re.I)
INITIAL = re.compile(r"\bICEs?\b|initial|first|1st", re.I)
UNSAFE = re.compile(
    r"[\x00-\x1f]|�|\\(?:begin|end)\{|\barray(?:\w+|\d|[.,{}])|<\||https?://|[\w.]+@[\w.]+\.[a-z]{2,}|\bdoi\s*:",
    re.I,
)
# Shared units in "125, 110 and 96 mAh/g" apply to the entire list.
NUM = r"\d+(?:\.\d+)?"
SEP = r"\s*(?:,\s*(?:and\s+)?|\band\s+|\bor\s+)\s*"
SEQ = rf"(?<![\d.\-+/])({NUM}(?:{SEP}{NUM})*)\s*"
SUFFIX = {
    **{p: u[1] for p, u in UNITS.items()},
    "c_rate": r"C\b(?!\s*/)",
    "cycle_number": r"(?:st|nd|rd|th)?\s*cycles?\b",
}
PATTERNS = {k: re.compile(SEQ + v, 0 if k == "c_rate" else re.I) for k, v in SUFFIX.items()}
RANGE = re.compile(r"\d\s*(?:-|/|\bto\b)\s*\d+(?:\.\d+)?\s*(?:%|mA\s*h|Wh|C\b|cycles?\b)", re.I)


def fields(text):
    t = re.sub(r"[$\\^_{}·]", "", normal(text))
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"(?<=\d)\s*[~∼]\s*(?=C\b)", " ", t)
    return {
        k: [float(v) for match in pattern.finditer(t) for v in re.findall(NUM, match[1])]
        for k, pattern in PATTERNS.items()
    }


def eligible_text(prop, t):
    if prop == RET:
        return (
            RET_WORD.search(t)
            and not EFF.search(t)
            and not re.search(r"\b(?:loss|decay|fade|degrad|decreas|recover)", t, re.I)
        )
    if prop == ICE:
        return EFF.search(t) and INITIAL.search(t) and not RET_WORD.search(t)
    if prop == VOLT:
        return re.search(r"averag|mean voltage", t, re.I)
    if prop == ENERGY:
        return re.search(r"energy", t, re.I)
    return not re.search(r"theoretical|\b1\s*C\s*=|\bcharge[ /-]+discharge capacities", t, re.I)


def printed_label(label, t):
    return (
        len(label) >= 2
        and re.search("[a-zA-Z]", label)
        and re.search(r"(?<![\w@/|+∥-])" + re.escape(label) + r"(?![\w@/|+∥-])", t)
        and not re.search(r"(?:doped|modified|coated)$", label, re.I)
        and not re.fullmatch(
            r"(?:the )?(?:sample|material|cathode|anode|electrode|cell|full cell|half cell|pristine|modified|composite|bare|this work|ICE|CE|SIB)s?",
            label,
            re.I,
        )
    )


def align(t, prop, records, f):
    """Match the entire list to same-page teacher observations, never a partial list."""
    vals = f[prop]
    if prop == CAP and len(re.findall(r"mA\s*h", t, re.I)) > len(vals):
        return []
    if prop in (RET, ICE) and re.search(r"[a-z]\d+(?:\.\d+)?\s*%", t):
        return []
    if prop in (RET, ICE) and t.count("%") > len(vals):
        return []
    if re.search(
        r"(?i)(?:above|over|more than|exceed(?:s|ing)?|less than|below|[<>≥≤])\s*\d+(?:\.\d+)?\s*"
        + UNITS[prop][1],
        t,
    ):
        return []
    if not vals or len(vals) > 8 or len(set(vals)) != len(vals) or not eligible_text(prop, t):
        return []
    if any(v <= 0 or v > 100 and prop in {ICE, RET} for v in vals):
        return []
    if len(re.findall(UNITS[prop][1], re.sub(r"[$\\^_{}·]", "", normal(t)), re.I)) > len(vals):
        return []
    matched = []
    for v in vals:
        choices = {}
        for mid, r in records:
            if r["property"] != prop or r["value"] != v or r["unit"] != UNITS[prop][0]:
                continue
            label = r["material_mention"].strip()
            if not printed_label(label, t):
                continue
            row = dict(material_mention=label, property=prop, value=v, unit=r["unit"])
            for attr in ("c_rate", "cycle_number"):
                nums = f[attr]
                x = r.get(attr)
                if nums and x not in nums:
                    break
                row[attr] = x if nums else None
            else:
                if valid(row):
                    choices[compact(row)] = (row, mid)
        if len(choices) != 1:
            return []
        matched.append(next(iter(choices.values())))
    names = [r["material_mention"] for r, _ in matched]
    if (
        "respectively" in t.lower()
        and len(set(names)) > 1
        and [t.index(n) for n in names] != sorted(t.index(n) for n in names)
    ):
        return []
    for attr in ("c_rate", "cycle_number"):
        nums = f[attr]
        assigned = [r[attr] for r, _ in matched]
        if nums and set(assigned) != set(nums):
            return []
        if len(set(nums)) > 1 and "respectively" in t.lower() and assigned != nums:
            return []
    if (
        len(matched) > 1
        and len(set(names)) == 1
        and not any(len(set(f[attr])) > 1 for attr in ("c_rate", "cycle_number"))
    ):
        return []
    if (
        len(matched) > 1
        and len(set(names)) == 1
        and len({(r["c_rate"], r["cycle_number"]) for r, _ in matched}) != len(vals)
    ):
        return []
    return matched


def partition(papers):
    plan = json.loads(Path("docs/sft-generalization/plan.json").read_bytes())
    chosen = json.loads(checked(BASE / "selection.json", plan["selection_sha256"]).read_bytes())
    exclude = {x["paper_id"] for x in chosen}
    check(len(exclude) == 100, "missing evaluation sources")
    for d in (
        "docs/v14-results",
        "docs/v13-results",
        "docs/stage3-independent",
        "outputs/stage4-v6/g4",
    ):
        paths = [p for p in Path(d).rglob("*") if p.suffix in (".csv", ".md", ".json", ".jsonl")]
        check(paths, "missing review sources")
        if d.endswith("/g4"):
            check(
                {"blind-key.jsonl", "desk-key.jsonl", "links.jsonl", "review.csv"}
                <= {p.name for p in paths},
                "incomplete G4 registry",
            )
        for file in paths:
            exclude.update(re.findall(r"\bP\d+\b", file.read_text()))
    manifest = json.loads((SFT / "file_manifest.json").read_bytes())
    previous = json.loads(
        checked(SFT / "split_manifest.json", manifest["split_manifest.json"]).read_bytes()
    )
    old = {p: split for split, ids in previous.items() for p in ids}
    grouped = {}
    for p in sorted(set(papers) - exclude):
        n = int(digest("nacathode-14b-v2:" + papers[p]["pdf_sha256"])[:8], 16) % 100
        grouped[p] = old.get(p, "test" if n < 10 else "val" if n < 20 else "train")
    return grouped, {key(x["excerpt"]).casefold() for x in chosen}


def read_graph(papers, nodes):
    pages = defaultdict(list)
    with nodes.open() as src:
        for node in map(json.loads, src):
            p = node.get("paper_id")
            if (
                p not in papers
                or node["_label"] != "Measurement"
                or node["data_origin"] != "pdf_model"
            ):
                continue
            raw = node["source_record_json"]
            r = json.loads(raw)
            if r["source"] != SOURCE or r["property"] not in UNITS:
                continue
            page = r["evidence_page"]
            check(
                r["paper_id"] == p
                and digest(raw) == node["source_record_sha256"]
                and r["chunk_id"] == f"pdf:{papers[p]['pdf_sha256']}:page:{page}",
                "graph source changed",
            )
            pages[p, page].append((node["id"], r))
    return pages


def spans(line):
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", line)
    for i, s in enumerate(sentences):
        if not 40 <= len(s) <= 850 or not re.search(r"mA\s*h|%|Wh|voltage", s, re.I):
            continue
        yield s, s
        if len(s) < 520:
            left = right = i
            while (left > 0 or right + 1 < len(sentences)) and len(
                " ".join(sentences[left : right + 1])
            ) < 520:
                if left > 0:
                    left -= 1
                elif right + 1 < len(sentences):
                    right += 1
            t = " ".join(sentences[left : right + 1])
            if 520 <= len(t) <= 1100 and t in line:
                yield s, t


def collect(papers, nodes, chunks, blocked):
    pages = read_graph(papers, nodes)
    seen = set()
    with chunks.open() as corpus:
        for chunk in map(json.loads, corpus):
            m = chunk["metadata"]
            p, page = m["paper_id"], m["page"]
            if p not in papers or m["modality"] != "text" or (p, page) not in pages:
                continue
            check(m["source_sha256"] == papers[p]["pdf_sha256"], "changed PDF")
            for line in chunk["page_content"].splitlines():
                for s, t in spans(line):
                    if UNSAFE.search(t) or RANGE.search(normal(s)) or re.search(r"\bC\s*/\s*\d", s):
                        continue
                    canon = key(t).casefold()
                    if (p, page, canon) in seen or any(x in canon or canon in x for x in blocked):
                        continue
                    seen.add((p, page, canon))
                    f = fields(s)
                    for prop in UNITS:
                        pairs = align(s, prop, pages[p, page], f)
                        if not pairs:
                            continue
                        labels = [row for row, _ in pairs]
                        if t != s:
                            if (
                                fields(t)[prop] != f[prop]
                                or len(labels) != 1
                                or not eligible_text(prop, t)
                            ):
                                continue
                            if prop == CAP and len(re.findall(r"mA\s*h", t, re.I)) != 1:
                                continue
                            if prop in (RET, ICE) and t.count("%") != 1:
                                continue
                            kind = "long"
                        elif len({r["material_mention"] for r in labels}) > 1:
                            kind = "multi"
                        elif len(labels) > 1:
                            kind = "rates"
                        else:
                            kind = "simple"
                        meta = dict(
                            paper_id=p,
                            source_sha256=papers[p]["pdf_sha256"],
                            page=page,
                            chunk_id=m["chunk_id"],
                            measurement_ids=[mid for _, mid in pairs],
                            anchor_sha256=digest(s),
                        )
                        yield (kind, prop, t, labels, meta)
                        if t != s:
                            continue
                        if prop == RET and not EFF.search(t) and not re.search(r"\bICE\b", t, re.I):
                            yield ("distractor", ICE, t, [], meta)
                        if prop == ICE and not RET_WORD.search(t):
                            yield ("distractor", RET, t, [], meta)
                        other = absent_property(t, prop)
                        if other and not fields(t)[other]:
                            yield ("absent", other, t, [], meta)


def combine(rows):
    """Pair two verbatim spans only when one material has explicitly distinct conditions."""
    groups = defaultdict(list)
    for row in rows:
        k, prop, t, labels, m = row
        if k not in ("multi", "simple") or len(t) > 510:
            continue
        for r in labels:
            if r["cycle_number"] or r["c_rate"]:
                groups[m["paper_id"], prop, r["material_mention"]].append(row)
    seen = set()
    for (_, prop, label), items in groups.items():
        for a, b in combinations(items, 2):
            records = a[3] + b[3]
            if len(records) > 8 or len({r["value"] for r in records}) != len(records):
                continue
            if set(a[4]["measurement_ids"]) & set(b[4]["measurement_ids"]):
                continue
            selected = [r for r in records if r["material_mention"] == label]
            if len(selected) != 2:
                continue
            if not any(
                all(r[x] is not None for r in selected) and selected[0][x] != selected[1][x]
                for x in ("c_rate", "cycle_number")
            ):
                continue
            if len(
                {(r["material_mention"], r["c_rate"], r["cycle_number"]) for r in records}
            ) != len(records):
                continue
            anchors = frozenset((a[4]["anchor_sha256"], b[4]["anchor_sha256"]))
            if len(anchors) != 2 or anchors in seen:
                continue
            seen.add(anchors)
            yield (
                "paired",
                prop,
                a[2] + "\n[...]\n" + b[2],
                records,
                dict(
                    paper_id=a[4]["paper_id"],
                    source_sha256=a[4]["source_sha256"],
                    spans=[a[4], b[4]],
                ),
            )


def anchors(m):
    return {item["anchor_sha256"] for item in m.get("spans", [m])}


def choose(rows, split):
    groups = defaultdict(list)
    for row in rows:
        groups[row[0]].append(row)
    if split == "train":
        groups["paired"] = list(combine(rows))
    rng = random.Random(14003)
    limits = (
        GOAL.copy()
        if split == "train"
        else dict(simple=45, multi=40, rates=30, distractor=20, long=15, absent=20)
    )
    if split == "test":
        limits = dict(simple=22, multi=20, rates=15, distractor=10, long=8, absent=12)
    chosen = []
    counts = Counter()
    by_paper = Counter()
    by_prop = Counter()
    used = set()
    positive = set()
    negative = set()
    paired = set()

    def pick(kind, n):
        pool = groups[kind]
        rng.shuffle(pool)
        pool.sort(
            key=lambda row: (
                len(row[3]) if kind == "paired" else 0,
                row[1] in (CAP, RET) if kind in ("simple", "distractor") else False,
            )
        )
        # Keep source diversity, then fill with less common combinations.
        for cap in (2, 4, 7, 10):
            for row in pool:
                if counts[kind] >= n:
                    return
                k, pr, t, rs, m = row
                paper = m["paper_id"]
                span = anchors(m)
                identifier = (key(t).casefold(), pr)
                if identifier in used or by_paper[paper] >= cap:
                    continue
                if k == "paired":
                    if paired & span:
                        continue
                elif not rs:
                    if negative & span:
                        continue
                    if k == "absent" and by_prop[k, pr] >= n * 0.6:
                        continue
                    if (
                        k == "distractor"
                        and pr == ICE
                        and by_prop[k, pr]
                        >= max(
                            by_prop["simple", ICE] + by_prop["multi", ICE] + by_prop["long", ICE],
                            int(n * 0.35),
                        )
                    ):
                        continue
                elif positive & span:
                    continue
                if len(t.encode()) + len(compact(rs).encode()) > 2800:
                    continue
                if k == "paired":
                    paired.update(span)
                elif rs:
                    positive.update(span)
                else:
                    negative.update(span)
                used.add(identifier)
                chosen.append(row)
                counts[kind] += 1
                by_prop[k, pr] += 1
                by_paper[paper] += 1

    for kind in ("rates", "multi", "long", "simple", "distractor", "absent"):
        pick(kind, limits[kind])
    if split == "train":
        pick("paired", limits["rates"] - counts["rates"])
        for k in ("multi", "simple", "long"):
            pick(k, counts[k] + sum(limits.values()) - len(chosen))
    rng.shuffle(chosen)
    return chosen


def token_length(tokenizer, sample):
    chat = "".join(
        "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
        for m in sample["messages"]
    )
    return len(tokenizer.encode(chat, add_special_tokens=False).ids)


def build(out, tokenizer_path):
    from tokenizers import Tokenizer

    check(not out.exists(), "output already exists")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    papers, nodes, chunks, hashes = sources()
    split, blocked = partition(papers)
    parts = defaultdict(list)
    for row in collect({p: papers[p] for p in split}, nodes, chunks, blocked):
        parts[split[row[4]["paper_id"]]].append(row)

    summary = dict(
        model="qwen3-14b",
        epochs=3,
        training_type="efficient_sft",
        status="local_candidates",
        pool="reserve",
        inputs=hashes,
        eligible=dict(Counter(split.values())),
        tokenizer_sha256=sha256(tokenizer_path.read_bytes()).hexdigest(),
        token_estimator="local Qwen3-Embedding-0.6B tokenizer with ChatML (proxy)",
        target_kinds=GOAL,
        proposed_max_length=1024,
        teacher=SOURCE,
    )
    excluded = set()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d = Path(tmp)
        ids = {}
        for part in ("test", "val", "train"):
            candidates = []
            for row in parts[part]:
                canonical = key(row[2]).casefold()
                if not any(x in canonical or canonical in x for x in excluded):
                    candidates.append(row)
            selected = choose(candidates, part)
            lengths = []
            ids[part] = sorted({m["paper_id"] for _, _, _, _, m in selected})
            check(bool(selected), "no rows")
            with (
                (d / f"{part}.jsonl").open("x") as data,
                (d / f"{part}.sources.jsonl").open("x") as src,
            ):
                for i, (kind, prop, t, labels, m) in enumerate(selected, 1):
                    sample = example(t, prop, labels)
                    line = compact(sample)
                    length = token_length(tokenizer, sample)
                    check(length + 128 <= summary["proposed_max_length"], "too long")
                    lengths.append(length)
                    excluded.add(key(t).casefold())
                    print(line, file=data)
                    print(
                        compact(
                            dict(
                                m,
                                line=i,
                                kind=kind,
                                property=prop,
                                measurements=len(labels),
                                tokens=length,
                                sha256=digest(line),
                            )
                        ),
                        file=src,
                    )
            summary[part] = dict(
                examples=len(selected),
                papers=len(ids[part]),
                kinds=dict(Counter(r[0] for r in selected)),
                properties=dict(Counter(r[1] for r in selected if r[3])),
                negative_queries=dict(Counter(r[1] for r in selected if not r[3])),
                records=sum(len(r[3]) for r in selected),
                max_tokens=max(lengths),
                tokens=sum(lengths),
                max_line_bytes=max(map(len, (d / f"{part}.jsonl").read_bytes().splitlines())),
            )
        check(len(set().union(*ids.values())) == sum(map(len, ids.values())), "paper overlap")
        estimate = summary["train"]["tokens"] * 3
        summary.update(
            estimated_training_tokens=estimate,
            estimated_yuan=str(Decimal(estimate) * Decimal("0.00003")),
            rate_per_1k_yuan="0.03",
        )
        for name, obj in [("split_manifest", ids), ("summary", summary)]:
            (d / f"{name}.json").write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        manifest = {p.name: sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}
        (d / "file_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        check(not out.exists(), "output changed")
        d.rename(out)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.tokenizer), indent=2))
