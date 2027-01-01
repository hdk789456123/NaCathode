"""Small A-only routing probes. Compare BM25 ranks under six query variants."""

import os
import sys

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from backend.domain.query_understanding import query_plan
from backend.infrastructure.retrieval.text_index import _BM25Index
from scripts.v13_explore_inputs import OUT, ROOT, check, d, read, save
from scripts.v13_explore_qa import Budget, digest, serial


def cases():
    q = read(ROOT / "outputs/stage6-v6/acceptance-20261224/live/scope.json")["queries"]
    return [
        (q[0], None, ["P0402"]),
        (q[1], None, ["P0571"]),
        ("那它在 1C 下呢？", q[2].replace("1C", "0.2C"), ["P0571"]),
        (
            "Compare the capacity retention of NFMC10 and NFM after 100 cycles at 1C in these two articles. "
            + q[2]
            + " "
            + q[0],
            None,
            ["P0571", "P0402"],
        ),
        (
            "NFMC10 层状氧化物正极在 1C、100 次循环后的比容量和容量保持率分别是多少？",
            None,
            ["P0571"],
        ),
        (
            "How does dual-site copper doping affect the air sensitivity and high voltage stability of NFMC10 layered oxide cathodes?",
            None,
            ["P0571"],
        ),
    ]


def run(live):
    allowed = set(d.sources())
    items = cases()
    check(all(set(ps) <= allowed for _, _, ps in items), "A only")
    scope = dict(
        inputs=digest(serial(items).encode()),
        strategy="BM25 top 10 per subquery, RRF 60, max 5 papers. Exploratory smoke only.",
        script=d.sha(__import__("pathlib").Path(__file__)),
    )
    path = OUT / "query-scope.json"
    if not path.exists():
        save(path, scope)
    check(scope == read(path), "query protocol")
    docs = []
    for r in d.rows((ROOT / read(d.PROFILE)["index"]).parent / "corpus/chunk_preview.jsonl"):
        meta = r["metadata"]
        if meta["paper_id"] in allowed:
            docs.append(
                Document(
                    page_content=r["page_content"],
                    metadata=dict(chunk_id=meta["chunk_id"], paper=meta["paper_id"]),
                )
            )
    idx = _BM25Index(docs, k1=1.5, b=0.75)
    b = Budget() if live else None
    results = []
    for i, (q, prior, ps) in enumerate(items):
        plan = query_plan(q, [HumanMessage(content=prior)] if prior else None)
        rewritten = plan.resolved_query
        intents = list(plan.intents) if len(plan.intents) > 1 else []
        step = [plan.step_back_query] if plan.step_back_query else []
        hyde = []
        if plan.allow_hyde and b:
            k = f"A-probe-{i}-hyde"
            raw = OUT / "responses" / (k + ".json")
            msg = [
                {
                    "role": "system",
                    "content": "Write a short English scientific hypothesis to expand retrieval for a sodium-ion battery question. Avoid numbers. Return JSON with a single nonempty text field hypothesis, up to 80 words.",
                },
                {"role": "user", "content": q},
            ]
            response = read(raw) if raw.exists() else b.call(k, "primary", msg, limit=200)
            obj = response["prediction"] or {}
            if (
                response["finish"] == "stop"
                and isinstance(obj.get("hypothesis"), str)
                and obj["hypothesis"].strip()
            ):
                hyde = [obj["hypothesis"]]
        groups = [
            [q],
            [rewritten],
            [q] + intents,
            [q] + hyde,
            [q] + step,
            [rewritten] + intents + hyde + step,
        ]
        r = dict(
            case=i,
            followup=bool(prior),
            rewritten=rewritten != q,
            intents=len(intents),
            hyde_allowed=plan.allow_hyde,
            hyde=len(hyde),
            step=len(step),
            arms=[],
        )
        for seq in groups:
            scores = {}
            for query in dict.fromkeys(seq):
                for rank, doc in enumerate(idx.search(query, top_k=10), 1):
                    key = (doc.metadata["paper"], doc.metadata["chunk_id"])
                    scores[key] = scores.get(key, 0) + 1 / (60 + rank)
            ranking = list(
                dict.fromkeys(k[0] for k in sorted(scores, key=scores.get, reverse=True))
            )[:5]
            r["arms"].append(
                dict(queries=len(set(seq)), ranking=ranking, found=set(ps) <= set(ranking))
            )
        results.append(r)
        print(
            i,
            r["rewritten"],
            r["intents"],
            r["hyde_allowed"],
            r["step"],
            [v["found"] for v in r["arms"]],
        )
    if b:
        b.client.close()
        save(OUT / "query-probe.json", results)


if __name__ == "__main__":
    os.umask(0o077)
    run(sys.argv[1:] == ["--authorized-once"])
