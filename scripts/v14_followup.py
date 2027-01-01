"""Post hoc diagnostics on frozen receipts, with no provider calls or change of scores."""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from scripts.v14_supplement import A6, ROOT, check, compare, lines, read, record, sha


def paired(aggregate):
    rows = []
    for folder, cohort in [(A6, "original"), (ROOT / "e1", "added")]:
        refs = defaultdict(list)
        aliases = defaultdict(list)
        for ref in lines(folder / "reference.jsonl"):
            p = ref["paper_id"]
            refs[p].append(record(ref, p, ref["id"], True))
        for g in read(
            folder / ("aliases.json" if cohort == "added" else "sensitivity/sample-groups.json")
        ):
            aliases[g["paper_id"]].append(g)
        stats = {}
        for r in lines(folder / "batch/output.jsonl"):
            _, arm, p = r["custom_id"].split("-")
            vals = json.loads(r["response"]["body"]["choices"][0]["message"]["content"])[
                "measurements"
            ]
            preds = [record(v, p, str(j)) for j, v in enumerate(vals, 1)]
            gold = refs[p]
            result = compare(
                gold,
                preds,
                paper_id=p,
                groups=aliases[p],
                ignore_extra=gold[0].conditions,
                keep_exact=True,
            )
            stats[p, arm] = [len(result["basic"]), len(result["matched"])]
        for p, refs_p in sorted(refs.items()):
            row = {"paper": p, "targets": len(refs_p)}
            for arm in ("PDF", "MD"):
                base, score = stats[p, arm]
                (ref,) = [r for r in aggregate["papers"] if r["arm"] == arm and r["paper"] == p]
                check((ref["targets"], ref["hits"]) == (len(refs_p), score), "frozen counts")
                row[arm + "_basic"] = base
                row[arm] = score
            rows.append(row)
    total = {k: sum(x[k] for x in rows) for k in ["targets", "PDF", "MD", "PDF_basic", "MD_basic"]}
    for row in rows:
        row["gap_without_paper_pp"] = round(
            100
            * (total["PDF"] - total["MD"] - row["PDF"] + row["MD"])
            / (total["targets"] - row["targets"]),
            4,
        )
    return dict(rows=rows, total=total)


def normalized(s):
    return re.sub(r"[\s‐‑–—−-]", "", unicodedata.normalize("NFKC", s)).casefold()


def numbers(text):
    return {Decimal(t) for t in re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?!\d|\.\d)", text)}


def routes(targets):
    groups = defaultdict(list)
    names = {
        (True, False): "docs",
        (False, True): "graph",
        (True, True): "both",
        (False, False): "neither",
    }
    for row in targets:
        groups[names[row["doc"], row["graph"]]].append(row["hit"])
    return {k: dict(n=len(hits), hits=sum(hits)) for k, hits in groups.items()}


def trace(aggregate):
    path = ROOT / "qa/live"
    scope = read(ROOT / "qa/scope.json")["rows"]
    receipts = {
        e["run"]: e["position"]
        for e in lines(path / "ledger.jsonl")
        if e["event"] == "reserved" and e["component"] == "answer_generation_stream"
    }
    reports = {r["run"]: r for r in aggregate["qa"]["runs"]}
    targets = []
    for i, case in enumerate(scope, 1):
        if not case["targets"]:
            continue
        run = f"full-{i}"
        resp = read(path / (run + ".json"))
        messages = read(path / f"request-{receipts[run]}.json")["messages"]
        prompt = messages[-1]["content"]
        steps, sep, evidence = prompt.partition("Retrieved evidence:")
        check(sep and case["query"] in [r["content"] for r in messages], "request")
        steps = steps.split("Planned steps:")[1].split("\n\n")[0]
        hist = messages[1]["content"].split()[0] if case["kind"] == "history" else None
        final = resp["retrieval"][-1]
        docs = {item.get("paper_id") for item in final["docs"]}
        graph = {item.get("paper_id") for item in final["graph"]}
        score = reports[run]
        check(
            score["grade"] in (0, 1)
            and score["hit"] == score["supported_hits"] == score["evidence"]
            and score["hit"] == score["grade"] * len(case["targets"]),
            "partial case needs individual review",
        )
        for t in case["targets"]:
            p = t["paper_id"]

            targets.append(
                dict(
                    case=i,
                    ref=t["id"],
                    kind=case["kind"],
                    doc=p in docs,
                    graph=p in graph,
                    cited=any(c["paper_id"] == p for c in resp["payload"]["citations"]),
                    number=Decimal(str(t["value"])) in numbers(evidence),
                    hit=bool(score["grade"]),
                    locator=score["locator"],
                    plan_label=normalized(hist) in normalized(steps) if hist else None,
                    query_label=all(
                        normalized(hist) in normalized(x["query"]) for x in resp["retrieval"]
                    )
                    if hist
                    else None,
                )
            )
    check(len(targets) == 40, "targets")
    return dict(
        n=len(targets),
        unique=len({t["ref"] for t in targets}),
        totals=dict(
            Counter(
                k
                for t in targets
                for k in ["doc", "graph", "cited", "number", "hit", "plan_label", "query_label"]
                if t[k]
            )
        ),
        by_route=routes(targets),
        rows=targets,
    )


def main():
    for line in Path("docs/v14-results/SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ", 1)
        check(sha(Path(path)) == expected, "frozen input")
    check(
        sha(ROOT / "LOCAL.sha256") == read(Path("docs/v14-results/sources.json"))["local_sha256"],
        "private manifest",
    )
    for line in (ROOT / "LOCAL.sha256").read_text().splitlines():
        expected, path = line.split("  ", 1)
        if "/qa/live/" in path or "e1" in path or path.endswith("/scope.json"):
            check(sha(Path(path)) == expected, "local input")
    a = read(Path("docs/v14-results/aggregate.json"))
    return dict(extraction=paired(a), qa=trace(a))


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2, sort_keys=True))
