"""Offline stage 7 rehearsal. Only the pinned A development archives are eligible."""

import json
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal

from backend.infrastructure.eval import dev_v13 as d
from backend.infrastructure.eval.v13_e1_diagnostics import known_fields_score
from backend.infrastructure.eval.v13_extraction_scoring import Record
from backend.infrastructure.eval.v13_stats import Result, Unit, compare
from scripts.score_v13_retrieval_dev import BASE, REFERENCE, score

AUDIT = BASE / "Q-retrieval-audit/dev-A-20261224-020305-999532/report.json"
A6 = d.ROOT / "outputs/stage2-v6/e1-A6"
LEDGER = d.ROOT / "outputs/stage6-v6/acceptance-20261224/live/ledger.jsonl"
PINNED = {
    AUDIT: "22ac1a38d3f5abf42105927c66cfbb108a05381e312ee455378881fa09d2023f",
    LEDGER: "cb742a6d5445c56c7ce168b00e040507118626c819434f9faccc368df9a41798",
    A6 / "reference.jsonl": "fb3a7b3c2db2b54dfaee7d2f473b1ce27993d393d75f0545fc7878e5663f1946",
    A6 / "batch/output.jsonl": "43f3c9e31d5de1cf44f7e3495374ad6a3505ed082740edd80196dfbed9bbb4f4",
    A6
    / "sensitivity/sample-groups.json": "25ac7f3433a7704af4835bd0e4eb2164de4005458ce1042bb35e8bdabfc047b7",
}
check = d.check


def check_pair(arms, qid, paper):
    check(set(arms) == {"Q2", "Q4", "Q5", "Q6"}, "missing arm")
    for name, r in arms.items():
        check(r["group"] == name and r["question_id"] == qid and r["passed"], "wrong row")
        channels = r["channels"]
        check(all(channels[k] == 30 for k in ("dense", "bm25")), "channel depth")
        check(channels.get("sparse") == (None if name == "Q2" else 30), "sparse")
        check(channels["rrf"] == channels["reranked"] == len(r["ranked"]) == 20, "depth")
        if name in ("Q2", "Q4"):
            check(
                not any(
                    r[k]
                    for k in (
                        "graph_query_attempted",
                        "sources",
                        "graph_evidence",
                        "graph_rag",
                        "projection",
                    )
                ),
                "text graph leak",
            )
            check(not {"candidate_pages", "graph_query"}.intersection(channels), "graph channel")
        else:
            check(
                all(
                    x["paper"] == paper and x["method"] == "template:source_record_lookup"
                    for x in r["sources"]
                ),
                "source mismatch",
            )
    for field in (
        "ranked",
        "text_pages",
        "plan",
        "channels",
        "sources",
        "graph_evidence",
        "graph_query_attempted",
        "graph_rag",
    ):
        check(arms["Q5"][field] == arms["Q6"][field], "different graph inputs")
    check(arms["Q5"]["projection"] is None, "Q5 projection")


def retrieval(allowed):
    audit = d.read(AUDIT)
    for name, digest in audit["inputs"].items():
        check(d.sha(d.ROOT / name) == digest, name)
    config = d.read(d.PROFILE)
    d.graph_files()
    index = d.ROOT / config["index"]
    check(d.sha(index / "manifest.json") == config["index_manifest_sha256"], "index")
    roster = d.read(REFERENCE / "anchors.json")
    check(len(roster) == len({x["paper"] for x in roster.values()}) == 39, "A roster")
    check(set(roster) == set(audit["ledger"]), "audit roster")
    by_question = defaultdict(dict)
    common = None
    for mode in ("text", "graph"):
        (folder,) = [
            d.ROOT / p.parent
            for name in audit["inputs"]
            if (p := d.Path(name)).name == "report.json"
            and p.parent.name.startswith(mode + "-dev-A-")
        ]
        protocol = d.read(folder / "protocol.json")
        check(protocol["version"] == "v1.3" and protocol["graph"] == (mode == "graph"), mode)
        check(
            protocol["binding"]["index_manifest_sha256"] == config["index_manifest_sha256"]
            and protocol["binding"]["structured_manifest_sha256"]
            == d.sha(index.parent / "corpus/manifest.json"),
            "corpus",
        )
        if common is None:
            common = protocol["inputs"]
            for path, digest in common.items():
                check(d.sha(d.ROOT / path) == digest, path)
        check(common == protocol["inputs"], "different input versions")
        check(score(folder)["groups"] == d.read(folder / "paper_metrics.json")["groups"], mode)
        for row in d.read(folder / "report.json")["items"]:
            by_question[row["question_id"]][row["group"]] = row
    counts = Counter()
    for qid, target in roster.items():
        paper = target["paper"]
        check(paper in allowed and paper == audit["ledger"][qid]["paper"], "A source")
        check_pair(by_question[qid], qid, paper)
        r = by_question[qid]["Q6"]
        counts[r["projection"]["status"]] += 1
        counts["query_attempted"] += int(r["graph_query_attempted"])
        counts["query_returned"] += int(bool(r["sources"]))
        counts["graph_evidence"] += int(bool(r["graph_evidence"]))
    return dict(
        questions=len(roster),
        traces=sum(map(len, by_question.values())),
        generated_pairs=0,
        q6=counts,
        binding=protocol["binding"],
        pilot_ids_in_original_order=list(roster)[:4],
        shared_inputs=common,
    )


def record(row, paper, key, reference=False):
    conditions = row if reference else row["conditions"]
    fields = {f: conditions.get(f) for f in d.FIELDS}
    fields["cell_type"] = row["cell_type"]
    return Record(
        key,
        row["material_mention"],
        row["property"],
        row["value"],
        row["unit"],
        fields,
        paper_id=paper,
    )


def extraction(allowed):
    refs = defaultdict(list)
    for x in d.rows(A6 / "reference.jsonl"):
        p = x["paper_id"]
        check(p in allowed and not x["human_verified"] and not x["independent"], "A6 scope")
        refs[p].append(record(x, p, x["id"], True))
    aliases = defaultdict(list)
    for x in d.read(A6 / "sensitivity/sample-groups.json"):
        check(x["paper_id"] in refs, "alias paper")
        aliases[x["paper_id"]].append(x)
    units = [Unit(p, (p,), len(refs[p])) for p in sorted(refs)]
    check(len(units) == 6 and sum(u.references for u in units) == 138, "A6 references")
    runs = {"E1-PDF": {}, "E1-MD": {}}
    details = {a: {} for a in runs}
    micro = 0
    for x in d.rows(A6 / "batch/output.jsonl"):
        arm, p = x["custom_id"].rsplit("-", 1)
        check(arm in runs and p in refs and p not in runs[arm], "missing or duplicate paper")
        check(not x.get("error") and x["response"]["status_code"] == 200, "archive status")
        body = x["response"]["body"]
        (choice,) = body["choices"]
        check(choice["finish_reason"] == "stop" and body["model"] == "qwen3.7-plus", "A6 model")
        micro += body["usage"]["prompt_tokens"] + 4 * body["usage"]["completion_tokens"]
        rows = json.loads(choice["message"]["content"])["measurements"]
        preds = [record(r, p, str(i)) for i, r in enumerate(rows, 1)]
        s = known_fields_score(refs[p], preds, paper_id=p, groups=aliases[p])
        details[arm][p] = s
        runs[arm][p] = Result(s["hits"], len(preds))
    stats = compare("E", units, runs, seed=20261224)
    summary = {}
    for arm, rows in details.items():
        h, n = (sum(x[k] for x in rows.values()) for k in ("hits", "predictions"))
        summary[arm] = dict(
            hits=h,
            predictions=n,
            micro_f1=2 * h / (n + stats["references"]),
            unjudged_fields=sum(len(x["unjudged_fields"]) for x in rows.values()),
        )
    return dict(
        scope="A6 AI-assisted, post-hoc aliases, exploratory only",
        details=details,
        summary=summary,
        difference=stats["difference"],
        ci95=stats["ci95"],
        references=stats["references"],
        seed=stats["seed"],
        draws=stats["bootstrap_draws"],
        archived_estimate_cny=str(Decimal(micro) / 1_000_000),
    )


def costs():
    events = list(d.rows(LEDGER))
    reserved, settled = ([r for r in events if r["event"] == k] for k in ("reserved", "settled"))
    check(len(reserved) == len(settled) == len({r["id"] for r in settled}) == 20, "ledger")
    components = defaultdict(Decimal)
    for i, (a, b) in enumerate(zip(reserved, settled, strict=True), 1):
        check(a["position"] == b["position"] == i and a["model"] == b["model"], "ledger order")
        components[a["component"]] += Decimal(b["estimated_cny"])
        check(sum(components.values()) == Decimal(b["sum_cny"]), "running cost")
    avg = (sum(components.values()) - components["text2cypher"]) / 4
    return dict(
        component_cny={k: str(v) for k, v in components.items()},
        qa_mean_cny=str(avg),
        scenarios_cny={str(n): str(n * avg) for n in (8, 78, 156, 800)},
    )


def main():
    for path, digest in PINNED.items():
        check(d.sha(path) == digest, path.name)
    allowed = d.sources()
    sources = [
        d.Path(__file__).resolve(),
        *sorted((d.ROOT / "backend/infrastructure/eval").glob("v13_*.py")),
    ]
    report = dict(
        protocol="v1.3",
        scope="A development only",
        formal_ready=False,
        fee_cny=0,
        external_calls=0,
        a_papers=len(allowed),
        inputs={str(p.relative_to(d.ROOT)): d.sha(p) for p in [*PINNED, *sources]},
        retrieval=retrieval(allowed),
        extraction=extraction(allowed),
        costs=costs(),
        pending=[
            "independent references",
            "paired generation and citations",
            "G2/G3 fixed alignment",
            "fractional-score power",
            "freeze and funding",
        ],
    )
    out = BASE / "stage7-preflight" / datetime.now().strftime("dev-A-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "report.json").open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
    print(out)
    print(report["retrieval"]["q6"], report["costs"])
    print({k: v for k, v in report["extraction"].items() if k != "details"})


if __name__ == "__main__":
    main()
