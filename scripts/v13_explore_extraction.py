"""Reuse the identical A6 references, aliases, and known-field scorer for all four PDF/MD arms."""

import json
from collections import defaultdict

from scripts.check_v13_stage7_dev import A6, extraction, known_fields_score, record
from scripts.v13_explore_inputs import OUT, check, d, save


def run():
    baseline = extraction(d.sources())
    refs = defaultdict(list)
    aliases = defaultdict(list)
    for r in d.rows(A6 / "reference.jsonl"):
        p = r["paper_id"]
        refs[p].append(record(r, p, r["id"], True))
    for row in d.read(A6 / "sensitivity/sample-groups.json"):
        aliases[row["paper_id"]].append(row)
    arms = baseline["summary"].copy()
    for arm in ["E2-OFF", "E3-BASE"]:
        folder = A6.parent / "e23-A6" / arm
        details = {}
        for x in d.rows(folder / "output.jsonl"):
            key, p = x["custom_id"].rsplit("-", 1)
            check(key == arm and p in refs and p not in details, "scope")
            check(not x.get("error") and x["response"]["status_code"] == 200, "provider")
            body = x["response"]["body"]
            (choice,) = body["choices"]
            check(body["model"] == "qwen3.7-plus" and choice["finish_reason"] == "stop", "receipt")
            rows = json.loads(choice["message"]["content"])["measurements"]
            preds = [record(r, p, str(i)) for i, r in enumerate(rows, 1) if r["value"] is not None]
            details[p] = known_fields_score(refs[p], preds, paper_id=p, groups=aliases[p])
            # Absent numeric values cannot match. Keep the original prediction denominator.
            details[p]["predictions"] = len(rows)
            details[p]["invalid"] = len(rows) - len(preds)
        check(set(details) == set(refs), "papers")
        h, n = (sum(r[k] for r in details.values()) for k in ["hits", "predictions"])
        arms[arm] = dict(
            hits=h,
            predictions=n,
            micro_f1=2 * h / (n + baseline["references"]),
            unjudged_fields=sum(len(x["unjudged_fields"]) for x in details.values()),
            invalid=sum(x["invalid"] for x in details.values()),
            sha=d.sha(folder / "output.jsonl"),
        )
    path = OUT / "extraction.json"
    if path.exists():
        check(d.read(path) == arms, "archive")
    else:
        save(path, arms)
    print(arms)


if __name__ == "__main__":
    run()
