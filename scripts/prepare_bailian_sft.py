"""Build the text-only NaCathode LoRA split offline. No remote operations."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

SOURCE = Path("training/lora/data_pdf_v6")
REVIEWS = Path("docs/v14-results")
POOL = Path("outputs/eval/v1.3/inputs/P0/pools.csv")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build():
    for filename, h in json.loads((SOURCE / "file_manifest.json").read_bytes()).items():
        check(digest((SOURCE / filename).read_bytes()) == h, filename)
    summary = json.loads((SOURCE / "data_summary.json").read_bytes())
    check(digest(POOL.read_bytes()) == summary["inputs"][str(POOL)], "pool drift")
    pools = {r["paper_id"]: r for r in rows(POOL)}
    excluded = set()
    for k, n in ((2, 50), (3, 73), (4, 30)):
        audit = rows(REVIEWS / f"g{k}-review.csv")
        check(len(audit) == n, "missing review")
        for r in audit:
            papers = re.findall(r"P[0-9]+", r["papers" if k == 2 else "paper"])
            check(papers and all(x in pools for x in papers), "missing paper")
            excluded.update(papers)
    blobs = {}
    stats = {}
    seen = set()
    for part in ("train", "val"):
        data = (SOURCE / f"{part}.jsonl").read_bytes().splitlines()
        meta = (SOURCE / f"{part}.sources.jsonl").read_bytes().splitlines()
        keep = []
        sources = set()
        counts = Counter()
        fragments = set()
        for idx, (sample, source) in enumerate(zip(data, meta, strict=True), 1):
            m = json.loads(source)
            paper = m["paper_id"]
            check(m["line"] == idx and digest(sample) == m["sha256"], "row alignment")
            check(
                pools[paper]["pool"] == "reserve"
                and pools[paper]["pdf_sha256"] == m["source_sha256"],
                "non-reserve or changed source",
            )
            if paper in excluded:
                continue
            row = json.loads(sample)
            messages = row["messages"]
            check(
                set(row) == {"messages"}
                and [x["role"] for x in messages] == ["system", "user", "assistant"],
                "schema",
            )
            check(
                all(set(x) == {"role", "content"} and x["content"].strip() for x in messages),
                "content",
            )
            check(
                len(sample) < 1600
                and not re.search(rb"<\|im_(start|end)\|>|sk-[a-zA-Z0-9]{20,}", sample),
                "unexpected content",
            )
            targets = json.loads(messages[-1]["content"])["measurements"]
            check(len(targets) == int(m["kind"] == "positive"), "targets")
            counts[targets[0]["property"] if targets else "absent"] += 1
            sources.add(paper)
            fragments.update([m["excerpt_sha256"], m["source_sha256"], paper])
            keep.append(sample)
        check(not seen.intersection(fragments), "split overlap")
        seen.update(fragments)
        blob = b"\n".join(keep) + b"\n"
        blobs[part] = blob
        stats[part] = dict(
            papers=len(sources),
            examples=len(keep),
            excluded_rows=len(data) - len(keep),
            counts=dict(counts),
            sha256=digest(blob),
            max_bytes=max(map(len, keep)),
        )
    return blobs, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out
    payload, report = build()
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for part, blob in payload.items():
        with (dest / f"nacathode-{part}.jsonl").open("xb") as f:
            f.write(blob)
    with (dest / "manifest.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
