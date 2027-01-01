"""Summarize A-only paper retrieval. Score after the last query, without opening any answer key."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from backend.infrastructure.eval import dev_v13 as dev

BASE = dev.ROOT / "outputs/eval/v1.3"
REFERENCE = BASE / "A-reference/dev-A-20261224-011602-177006"


def paper_score(row, paper):
    ranked = list(dict.fromkeys(d["paper"] for d in row["ranked"] if d["paper"]))
    pos = ranked.index(paper) + 1 if paper in ranked else None
    context = {d["paper"] for d in row["text_pages"]}
    graph = {d["paper"] for d in row["sources"] + row["graph_evidence"]}
    return dict(
        recall5=int(paper in ranked[:5]),
        recall10=int(paper in ranked[:10]),
        mrr20=1 / pos if pos else 0,
        ndcg5=1 / math.log2(pos + 1) if pos and pos <= 5 else 0,
        text_context=int(paper in context),
        graph_context=int(paper in graph),
        combined_context=int(paper in context | graph),
    )


def score(folder):
    report = dev.read(folder / "report.json")
    protocol = dev.read(folder / "protocol.json")
    graph = protocol["graph"]
    groups = ("Q5", "Q6") if graph else ("Q2", "Q4")
    anchors = REFERENCE / "anchors.json"
    dev.check(
        protocol["mode"] == "dev39"
        and not protocol["generation"]
        and not protocol["external_calls"],
        "mode",
    )
    dev.check(
        dev.sha(anchors) == "04373101d2f514e53075331162e9b249a60a18d5681048d22bc8ed4d06710915",
        "anchors",
    )
    dev.check(
        dev.sha(REFERENCE / "questions.json")
        == "e406e31df20bff4b8deb1e90ed9603f48f3d65979fa483c76f3f202b8fd22ddb",
        "questions",
    )
    labels = dev.read(anchors)
    questions = dev.read(REFERENCE / "questions.json")
    dev.check(
        list(questions) == list(labels) and list(questions.values()) == protocol["queries"], "order"
    )
    dev.check(len(report["items"]) == 78 and len(labels) == 39, "denominator")
    dev.check(report["passed"], "inspect failed path checks before reporting")
    if graph:
        dev.check(
            bool(protocol["binding"].get("graph_manifest_sha256"))
            and protocol["db"] == "bolt://127.0.0.1:27687",
            "graph source",
        )
        dev.check(any(x["sources"] for x in report["items"]), "no graph query hits")
    results = {}
    for j, group in enumerate(groups):
        entries = {}
        for i, (key, ref) in enumerate(labels.items()):
            row = report["items"][2 * i + j]
            dev.check(
                row["group"] == group
                and row["position"] == i
                and row["question_id"] == key
                and row == dev.read(folder / f"{i}-{group}.json")
                and row["passed"],
                key,
            )
            if not graph:
                dev.check(
                    not row["sources"]
                    and not row["graph_evidence"]
                    and not row["graph_query_attempted"]
                    and "candidate_pages" not in row["channels"],
                    "graph leakage",
                )
            entries[key] = paper_score(row, ref["paper"])
        results[group] = dict(
            n=len(entries),
            macro={
                k: mean(row[k] for row in entries.values()) for k in next(iter(entries.values()))
            },
            items=entries,
        )
    return dict(
        groups=results,
        report_sha256=dev.sha(folder / "report.json"),
        protocol_sha256=dev.sha(folder / "protocol.json"),
        script_sha256=dev.sha(Path(__file__)),
        scope="A only. First occurrence of each paper among 20 reranked chunks. No page or answer accuracy.",
        fee_cny=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    dev.check(folder.parent == BASE / "Q-retrieval", "expected Q-retrieval directory")
    metrics = score(folder)
    with (folder / "paper_metrics.json").open("x") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print({k: v["macro"] for k, v in metrics["groups"].items()})
