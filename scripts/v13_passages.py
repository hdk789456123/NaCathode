"""One reading diagnostic per explicit locator. Never use reference spans for generation."""

import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.v13_explore_inputs import OUT, P3, ROOT, C, check, d, read, save
from scripts.v13_explore_qa import ROSTER, SYSTEM, Budget, digest, finalize, serial

BASE = OUT / "passages"


def select(question, lines):
    pos = re.search(r"use only lines? (\d+(?:, \d+)*) of full\.md\.", question)
    if pos:
        indices = [int(n) for n in pos[1].split(", ")]
        check(all(1 <= n <= len(lines) for n in indices), "line outside document")
        return [{"line": n, "text": lines[n - 1]} for n in indices]
    pos = re.search(
        r"restrict the evidence to full\.md line (\d+), characters (\d+)–(\d+) \(one-based, inclusive\)",
        question,
    )
    check(pos is not None, "missing locator")
    n, a, b = map(int, pos.groups())
    check(1 <= n <= len(lines) and 1 <= a <= b <= len(lines[n - 1]), "invalid locator")
    return [{"line": n, "text": lines[n - 1][a - 1 : b]}]


def messages(item, src):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": serial(dict(question=item["question"], sources=src))},
    ]


def prepare():
    check(d.sha(OUT / "roster.json") == ROSTER, "scope")
    rows = [
        x
        for x in read(OUT / "roster.json")
        if x["pool"] == "C" and x["kind"] not in ("single", "multi")
    ]
    check(len(rows) == 99, "count")
    review = "review/review.jsonl"
    check(d.sha(C / review) == read(P3 / "seal.json")["sha"][review], "document fingerprints")
    expected = {x["paper_id"]: x["source_sha256"] for x in d.rows(C / review)}
    docs = {r["paper_id"]: Path(r["md_path"]) for r in d.rows(d.REGISTRY) if r.get("md_path")}
    inputs = []
    for x in rows:
        p = x["paper"]
        file = docs[p]
        check(
            file.resolve().is_relative_to(ROOT / "data/processed/mineru")
            and file.name == "full.md"
            and d.sha(file) == expected[p],
            "source",
        )
        selected = select(x["question"], file.read_text().splitlines())
        src = {str(i): dict(paper=p, **row) for i, row in enumerate(selected, 1)}
        check(all(a["text"].strip() for a in selected), "empty passage")
        inputs.append(dict(item=x, sources=src, sha=digest(serial(messages(x, src)).encode())))
    print(len(inputs), max(len(serial(x["sources"])) for x in inputs))
    BASE.mkdir()
    save(BASE / "inputs.json", inputs)
    save(
        BASE / "scope.json",
        dict(
            sha=d.sha(BASE / "inputs.json"),
            script=d.sha(Path(__file__)),
            runner=d.sha(ROOT / "scripts/v13_explore_qa.py"),
            purpose="one supplied passage per question, no retrieval comparison",
        ),
    )


def process(budget, row):
    item, src = row["item"], row["sources"]
    key = item["id"] + "-passage"
    request = messages(item, src)
    check(digest(serial(request).encode()) == row["sha"], "input changed")
    out = BASE / (key + ".json")
    raw = OUT / "responses" / (key + ".json")
    if out.exists():
        check(key in budget.keys and raw.exists() and read(out)["prompt"] == row["sha"], "resume")
        return
    reply = read(raw) if raw.exists() else budget.call(key, "primary", request)
    save(out, dict(key=key, prompt=row["sha"], **finalize("passage", reply, src)))
    print(key, budget.used / 1e6, flush=True)


def run():
    plan = read(BASE / "scope.json")
    check(
        plan["sha"] == d.sha(BASE / "inputs.json")
        and plan["script"] == d.sha(Path(__file__))
        and plan["runner"] == d.sha(ROOT / "scripts/v13_explore_qa.py"),
        "scope changed",
    )
    budget = Budget()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda row: process(budget, row), read(BASE / "inputs.json")))
    budget.client.close()


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] == ["--authorized-once"]:
        run()
    elif len(sys.argv) == 1:
        prepare()
    else:
        raise SystemExit("no arguments for offline preparation or --authorized-once")
