"""Trace numeric candidates without equating a matching number with a correct measurement."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

from scripts.v13_explore_inputs import OUT, ROOT, C, check, d, read, save
from scripts.v13_explore_qa import packet
from scripts.v13_explore_report import numeric


def run(folder):
    items = {x["id"]: x for x in read(OUT / "roster.json")}
    records = defaultdict(list)
    refs = {
        x["question_id"]: x
        for x in d.rows(C / "numeric/numeric_candidates.jsonl")
        if x.get("status") == "candidate"
    }
    papers = {x["paper"] for x in items.values() if x["kind"] in ("single", "multi")}
    view = ROOT / "outputs/stage4-v6/g3-final/view.jsonl"
    check(d.sha(view) == read(view.parent / "report.json")["sha256"]["view.jsonl"], "view")
    for row in d.rows(view):
        p = row["record"]["paper_id"]
        if p in papers:
            records[p].append(row)
    diagnostics = []
    failures = []
    for x in read(folder / "scores.json"):
        key = x["id"] + "-" + x["arm"]
        if x["score"] == 0:
            raw = read(OUT / "responses" / (key + ".json"))
            judge = OUT / "review" / (key + "-review.json")
            failures.append(
                dict(
                    key=key,
                    arm=x["arm"],
                    reason=x["reason"],
                    finish=raw["finish"],
                    review=read(judge)["result"] if judge.exists() else None,
                )
            )
        if x["arm"] != "Q6":
            continue
        r = refs[x["id"]]
        check(r["paper_id"] == x["paper"] and r["evidence"], "source")
        candidates = [y for y in records[x["paper"]] if numeric(y["record"], r)]
        src, _ = packet(items[x["id"]], "Q6")
        graph = [a for a in src.values() if a.get("id") and numeric(a, r)]
        a = read(OUT / "answers" / (key + ".json"))
        selected = a.get("answer", {}).get("measurement")
        diagnostics.append(
            dict(
                id=x["id"],
                paper=x["paper"],
                reference_lines=[v["line"] for v in r["evidence"]],
                matching_values=[y["measurement_id"] for y in candidates],
                in_context=[y["id"] for y in graph],
                projected_id=src[selected]["id"] if x["bound"] else None,
                correct=x["score"],
                reason=x["reason"],
            )
        )
    check(len(diagnostics) == 88, "coverage")
    levels = Counter()
    for x in diagnostics:
        has = bool(x["matching_values"])
        seen = bool(x["in_context"])
        correct = x["correct"] == 1
        levels["value_in_graph"] += has
        levels["value_in_sent_records"] += seen
        levels["correct_without_value_in_sent_records"] += correct and not seen
        levels["incorrect_despite_value_in_sent_records"] += not correct and seen
    summary = dict(
        candidates=levels,
        failed=len(failures),
        by_arm=Counter(f["arm"] for f in failures),
        finish=Counter(f["finish"] for f in failures if f["reason"] == "invalid"),
    )
    print(summary)
    for filename, content in [
        ("trace.json", diagnostics),
        ("failure-review.json", failures),
        ("flow.json", summary),
    ]:
        path = folder / filename
        if path.exists():
            check(read(path) == content, "changed")
        else:
            save(path, content)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
