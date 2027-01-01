"""Optional direct and BM25-only controls on the same numeric questions."""

import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from scripts.v13_explore_inputs import OUT, ROOT, C, check, d, read, save
from scripts.v13_explore_qa import ROSTER, SYSTEM, Budget, digest, finalize, serial
from scripts.v13_explore_report import case, summary
from scripts.v13_explore_review import REVIEW, parse, prompt

DIR = OUT / "simple"
DIRECT = SYSTEM.replace(
    "using only the supplied evidence", "using your existing knowledge without retrieval"
).replace("When the evidence does not resolve a value", "When you cannot identify a value")


def prepare():
    check(d.sha(OUT / "roster.json") == ROSTER, "roster")
    items = [x for x in read(OUT / "roster.json") if x["kind"] in ("single", "multi")]
    check(len(items) == 88, "count")
    db = ROOT / read(d.PROFILE)["index"] / "documents.sqlite3"
    rows = []
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as sql:
        for x in items:
            ev = read(OUT / "evidence" / (x["id"] + ".json"))
            check(all(ev[k] == v for k, v in x.items()), "scope")
            src = {}
            for hit in ev["ranks"][0][:5]:
                if hit["paper"] != x["paper"]:
                    continue
                doc = json.loads(
                    sql.execute(
                        "select row_json from documents where chunk_id=?", (hit["chunk"],)
                    ).fetchone()[0]
                )
                meta = doc["metadata"]
                check(meta["paper_id"] == x["paper"], "paper")
                rec = dict(paper=x["paper"], pages=[meta.get("page")], text=doc["page_content"])
                if len(serial({**src, len(src) + 1: rec})) > 8000:
                    break
                src[len(src) + 1] = rec
            for arm in ["Q0", "Q1"]:
                rows.append(dict(item=x, arm=arm, src=src if arm == "Q1" else {}))
    DIR.mkdir()
    save(DIR / "inputs.json", rows)
    save(
        DIR / "plan.json",
        dict(
            script=d.sha(Path(__file__)),
            inputs=d.sha(DIR / "inputs.json"),
            purpose="Direct local identifier with no evidence vs BM25 first five unexpanded chunks, paper-filtered. Numeric target rubric shared.",
        ),
    )
    print(len(rows))


def generate(b, row):
    x, arm, src = row["item"], row["arm"], row["src"]
    key = x["id"] + "-" + arm
    messages = [
        dict(role="system", content=DIRECT if arm == "Q0" else SYSTEM),
        dict(role="user", content=serial(dict(question=x["question"], sources=src))),
    ]
    path = DIR / (key + ".json")
    sha = digest(serial(messages).encode())
    if not path.exists():
        raw = OUT / "responses" / (key + ".json")
        reply = read(raw) if raw.exists() else b.call(key, "primary", messages)
        save(path, dict(key=key, prompt=sha, **finalize(arm, reply, src)))
    rec = read(path)
    check(rec["prompt"] == sha and key in b.keys, "prompt")
    if rec["status"] == "success":
        # Q2 selects the common numeric rubric only. No group label is sent.
        req = prompt(x, "Q2", rec, src)
        review = key + "-review"
        output = REVIEW / (review + ".json")
        if not output.exists():
            raw = OUT / "responses" / (review + ".json")
            reply = read(raw) if raw.exists() else b.call(review, "judge", req, limit=480)
            save(output, dict(sha=digest(serial(req).encode()), result=parse(reply)))
    print(key, b.used / 1e6, flush=True)


def run(live):
    plan = read(DIR / "plan.json")
    check(
        plan["script"] == d.sha(Path(__file__)) and plan["inputs"] == d.sha(DIR / "inputs.json"),
        "plan",
    )
    inputs = read(DIR / "inputs.json")
    if live:
        b = Budget()
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda r: generate(b, r), inputs))
        b.client.close()
    refs = {
        r["question_id"]: r
        for r in d.rows(C / "numeric/numeric_candidates.jsonl")
        if r.get("status") == "candidate"
    }
    results = []
    for row in inputs:
        x, a = row["item"], row["arm"]
        rec = read(DIR / (x["id"] + "-" + a + ".json"))
        stats = case(x, "Q2", rec, {int(k): v for k, v in row["src"].items()}, refs[x["id"]])
        results.append(dict(stats, arm=a))
    result = {a: summary([r for r in results if r["arm"] == a]) for a in ("Q0", "Q1")}
    for name, data in [("scores.json", results), ("report.json", result)]:
        file = DIR / name
        if file.exists():
            check(data == read(file), "parity")
        else:
            save(file, data)
    print(result)


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) == 1:
        prepare()
    elif sys.argv[1:] in (["--authorized-once"], ["--score"]):
        run(sys.argv[1] == "--authorized-once")
    else:
        raise SystemExit("prepare with no flags, --score or --authorized-once")
