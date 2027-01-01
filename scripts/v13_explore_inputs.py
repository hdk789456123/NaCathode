"""Prepare sealed exploratory questions and evidence without answer keys in the runner."""

import csv
import json
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from backend.infrastructure.eval import dev_v13 as d
from scripts.check_v13_stage7_dev import AUDIT, PINNED
from scripts.score_v13_retrieval_dev import REFERENCE

ROOT = d.ROOT
OUT = ROOT / "outputs/stage7-v6/run1"
P3 = d.P0.parent / "P3"
C = P3 / "sealed"
check = d.check
read = d.read


def save(file, data):
    with file.open("x") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def prepare():
    seal = read(P3 / "seal.json")
    for name, sha in seal["sha"].items():
        check(d.sha(C / name) == sha, name)
    check(d.sha(AUDIT) == PINNED[AUDIT], "audit")
    for name, digest in read(AUDIT)["inputs"].items():
        check(d.sha(ROOT / name) == digest, name)
    a = d.sources()
    questions = read(REFERENCE / "questions.json")
    check(
        d.sha(REFERENCE / "questions.json")
        == read(REFERENCE / "manifest.json")["hashes"]["questions.json"],
        "A questions",
    )
    items = [
        dict(
            id=k,
            question=q,
            paper=read(REFERENCE / "anchors.json")[k]["paper"],
            pool="A",
            kind="numeric",
        )
        for k, q in list(questions.items())[:4]
    ]
    check(all(x["paper"] in a for x in items), "A source")
    with (C / "membership.csv").open() as fp:
        members = {r["paper_id"]: r for r in csv.DictReader(fp)}
    pool = {x["paper_id"]: x for x in d.csv_rows(d.P0 / "pools.csv") if x["pool"] == "C"}
    check(
        len(members) == len(pool) == len(set(r["cluster"] for r in pool.values())) == 200
        and set(pool) == set(members),
        "C",
    )
    seen = set()
    for file in ["numeric/numeric_candidates", "secondary/questions"]:
        for row in d.rows(C / (file + ".jsonl")):
            p = row["paper_id"]
            mem = members[p]
            check(
                p not in seen and int(mem["order"]) == row["order"] and p not in a, "source overlap"
            )
            seen.add(p)
            if mem["eligible_exploratory"] != "True":
                continue
            q = row["question"]
            check(p in q and set(re.findall(r"\bP\d{4}\b", q)) == {p}, "source scope")
            items.append(
                dict(
                    id=row.get("question_id") or row["qid"],
                    question=q,
                    paper=p,
                    pool="C",
                    kind=mem["category"],
                )
            )
    check(len(seen) == 200 and len(items) == len({r["id"] for r in items}) == 191, "scope")
    check(sum(r["kind"] in ("single", "multi") for r in items) == 88, "numeric")
    save(OUT / "roster.json", items)
    print("roster", len(items), d.sha(OUT / "roster.json"))


def compact(doc):
    m = doc.metadata
    return dict(
        paper=m["paper_id"],
        chunk=m["chunk_id"],
        pages=m.get("context_pages", []),
        text=doc.page_content,
        items=m.get("context_items", []),
        modality=m.get("modality"),
    )


def measurement(r):
    src = json.loads(r["source_record_json"])
    return dict(
        id=r["_key"],
        paper=r["paper_id"],
        page=src.get("evidence_page"),
        sample=r.get("material_mention"),
        property=r["property"],
        value=r["value"],
        unit=r["unit"],
        conditions={k: r[k] for k in (*d.FIELDS, "cell_type") if r.get(k) is not None},
        quote=src.get("evidence_quote", "")[:320],
    )


def graph_data():
    _, nodes = d.graph_files()
    return {r["_key"]: measurement(r) for r in d.rows(nodes) if r["_label"] == "Measurement"}


def a_replay(items, index, graph):
    from langchain_core.documents import Document

    from backend.infrastructure.retrieval.structured_search import expand

    audit = read(AUDIT)
    folders = [ROOT / Path(x).parent for x in audit["inputs"] if x.endswith("/report.json")]
    with (
        closing(
            sqlite3.connect(
                (index / "documents.sqlite3").as_uri() + "?mode=ro&immutable=1", uri=True
            )
        ) as catalog,
        closing(
            sqlite3.connect(
                (index.parent / "corpus/parents.sqlite3").as_uri() + "?mode=ro&immutable=1",
                uri=True,
            )
        ) as parents,
    ):
        for i, r in enumerate(items):
            arms = {}
            for folder in folders:
                for file in folder.glob(f"{i}-Q*.json"):
                    row = read(file)
                    check(
                        row["question_id"] == r["id"]
                        and row in read(folder / "report.json")["items"],
                        "replay",
                    )
                    docs = [
                        Document(
                            **json.loads(
                                catalog.execute(
                                    "select row_json from documents where chunk_id=?", (m["chunk"],)
                                ).fetchone()[0]
                            )
                        )
                        for m in row["ranked"]
                    ]
                    allowed = {m["chunk"] for m in row["text_pages"] if m["paper"] == r["paper"]}
                    snippets = [
                        compact(doc)
                        for doc in expand(parents, docs, query=r["question"])
                        if doc.metadata["chunk_id"] in allowed
                    ]
                    keys = list(
                        dict.fromkeys(
                            [x["id"] for x in row["sources"]]
                            + [
                                x["measurement"].removeprefix("Measurement:")
                                for x in row["graph_evidence"]
                                if x.get("measurement")
                            ]
                        )
                    )
                    arms[row["group"]] = dict(
                        text=snippets,
                        graph=[
                            graph[k] for k in keys if k in graph and graph[k]["paper"] == r["paper"]
                        ],
                        projection=row["projection"],
                    )
            check(set(arms) == {"Q2", "Q4", "Q5", "Q6"} and arms["Q4"]["text"], "A replay scope")
            save(
                OUT / "evidence" / (r["id"] + ".json"),
                dict(**r, arms=arms, source="archived ranks, re-expanded"),
            )
            print("replayed", i, flush=True)


def retrieve(items, graph):
    import torch
    from langchain_core.documents import Document

    from backend.config.containers import Container
    from backend.config.v2_features import V2FeatureSettings
    from backend.infrastructure.eval.workflow_protocol import (
        IsolatedAppSettings,
        IsolatedV2Features,
    )
    from backend.infrastructure.retrieval.graph_retrieval import retrieve_graph_context
    from backend.infrastructure.retrieval.structured_search import (
        candidate_chunks,
        expand,
        fuse,
        rerank,
        search_query,
    )
    from backend.infrastructure.retrieval.text_index import _BM25Index

    torch.set_num_threads(3)
    v = V2FeatureSettings()
    check(v.neo4j_uri == "bolt://127.0.0.1:27687", "local graph")
    f = IsolatedV2Features(
        _env_file=None,
        graph_query_enabled=True,
        graph_query_text2cypher=False,
        neo4j_uri=v.neo4j_uri,
        neo4j_user=v.neo4j_user,
        neo4j_password=v.neo4j_password,
    )
    s = IsolatedAppSettings(
        _env_file=None,
        api_retrieval_profile=str(d.PROFILE),
        chat_primary_provider="none",
        chat_fast_provider="none",
        chat_judge_provider="none",
        memory_enabled=False,
        mcp_enabled=False,
        hyde_enabled=False,
        graph_retrieval_enabled=True,
        graph_entity_linking_enabled=False,
        graph_entity_resolution_enabled=True,
        langsmith_tracing=False,
    )
    c = Container(s, v2_features=f)
    service = c.retrieval_service
    st = service.structured
    check(
        st.predict and c.has_bound_graph and c.graph_reader and d.sha(st.parents) == st.expected,
        "binding",
    )
    titles = {r["paper_id"]: r["title"] for r in d.rows(d.REGISTRY)}
    check(st.index.manifest["collection_name"] == "structured_rc3", "collection")
    tag = "mps" if torch.backends.mps.is_available() else "cpu"
    model = st.predict
    model.model.to(tag)

    def predict(pairs):
        result = []
        with torch.inference_mode():
            for start in range(0, len(pairs), 4):
                batch = model.tokenizer(
                    pairs[start : start + 4], padding=True, truncation=False, return_tensors="pt"
                ).to(tag)
                result.extend(model.model(**batch).logits.flatten().cpu().tolist())
        return result

    print("ready", tag, flush=True)
    with closing(sqlite3.connect(st.parents.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for i, item in enumerate(items):
            file = OUT / "evidence" / (item["id"] + ".json")
            if file.exists():
                check(read(file)["id"] == item["id"], "resume")
                continue
            if tag == "mps":
                torch.mps.empty_cache()
            start = time.monotonic()
            p = item["paper"]
            question = item["question"]
            q = search_query(question + " " + titles[p])
            channels = st._channels(q, "hybrid")
            dense, sparse, bm = [channels[k] for k in ("dense", "sparse", "bm25")]
            baseline = fuse([dense, bm])
            hybrid = fuse([dense, sparse, bm])
            hints = candidate_chunks(question, st.candidate_pages)
            enhanced = fuse([dense, sparse, bm, hints])
            docs = {z.metadata["chunk_id"]: z for z in baseline + hybrid + enhanced}
            values = predict([(q, z.page_content) for z in docs.values()])
            scores = {z.page_content: val for z, val in zip(docs.values(), values, strict=True)}

            def rank(seq, q=q, scores=scores):
                return rerank(q, seq, lambda pairs: [scores[text] for _, text in pairs])

            def text(seq, question=question, p=p):
                return [
                    compact(z)
                    for z in expand(db, seq, query=question, budget=st.budget, length=st.length)
                    if z.metadata["paper_id"] == p
                ]

            def trace(seq):
                return [
                    dict(
                        paper=z.metadata["paper_id"],
                        chunk=z.metadata["chunk_id"],
                        items=z.metadata.get("source_items", []),
                    )
                    for z in seq[:20]
                ]

            q2, q4, q5 = map(rank, (baseline, hybrid, enhanced))
            arms = {"Q2": dict(text=text(q2), graph=[]), "Q4": dict(text=text(q4), graph=[])}
            rag = retrieve_graph_context(question, service._runtime_settings)
            ids = [
                (z.metadata.get("measurement_id") or "").removeprefix("Measurement:")
                for z in (rag.evidence_documents if rag else [])
                if z.metadata.get("paper_id") == p
            ]
            rows = c.graph_reader.read(
                "MATCH (x:Measurement) WHERE x.paper_id = $paper RETURN x.measurement_id AS id, x.value AS value, x.unit AS unit ORDER BY id LIMIT 500",
                {"paper": p},
            )
            candidates = []
            for row in rows:
                key = row["id"].removeprefix("Measurement:")
                m = graph[key]
                check(
                    m["paper"] == p and m["value"] == row["value"] and m["unit"] == row["unit"],
                    "graph parity",
                )
                candidates.append(
                    Document(
                        page_content=json.dumps(m, ensure_ascii=False),
                        metadata={"chunk_id": key, "paper_id": p},
                    )
                )
            rag_ids = list(ids)
            if candidates:
                ids.extend(
                    z.metadata["chunk_id"]
                    for z in _BM25Index(candidates, k1=1.5, b=0.75).search(question, top_k=6)
                )
            records = [
                graph[k] for k in dict.fromkeys(ids) if k in graph and graph[k]["paper"] == p
            ][:6]
            arms["Q5"] = arms["Q6"] = dict(text=text(q5), graph=records)
            ranks = [bm, dense, sparse, fuse([dense, sparse]), hybrid, q4, q5]
            result = dict(
                **item,
                arms=arms,
                seconds=time.monotonic() - start,
                db_rows=len(rows),
                rag_ids=rag_ids,
                device=tag,
                ranks=[trace(seq) for seq in ranks],
            )
            save(file, result)
            print(i, item["id"], len(rows), len(records), round(result["seconds"], 2), flush=True)


if __name__ == "__main__":
    import sys

    os.umask(0o077)
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["pilot"]:
        (OUT / "evidence").mkdir()
        a_replay(read(OUT / "roster.json")[:4], ROOT / read(d.PROFILE)["index"], graph_data())
    elif sys.argv[1:] == ["retrieve"]:
        retrieve(
            [r for r in read(OUT / "roster.json") if r["kind"] in ("single", "multi")], graph_data()
        )
    else:
        raise SystemExit("prepare | pilot | retrieve")
