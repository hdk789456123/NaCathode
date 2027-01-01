"""Read-only, post-run audit of the first paired v1.3 A retrieval traces."""

import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from backend.infrastructure.eval import dev_v13 as d
from backend.infrastructure.ingestion.retrieval_corpus import source_fields
from scripts.score_v13_retrieval_dev import BASE, REFERENCE

RUN = d.ROOT / "outputs/stage6-v6/first39"
EXACT = BASE / "record-coverage/dev-A-20261224-011343-573454"
check = d.check


def connect(path):
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True))


def locate(blocks, source, ref):
    paper = ref["paper"]
    md = Path(source["md_path"])
    check(d.sha(md) == ref["md_sha256"], paper)
    lines = md.read_text().splitlines(keepends=True)
    fields = {}
    for item, page, raw, offsets in blocks.execute(
        "select item,page,raw_json,md_offsets from blocks where paper=?", (paper,)
    ):
        data = json.loads(raw)
        check(page == data["page_idx"] + 1, paper)
        values = dict(source_fields(data))
        for pointer, offset in json.loads(offsets):
            fields.setdefault((offset, values[pointer]), []).append((item, page))
    out = []
    for line in ref["lines"]:
        quote = lines[line - 1].strip()
        start = len("".join(lines[: line - 1])) + lines[line - 1].index(quote)
        pairs = fields.get((start, quote), [])
        check(len(pairs) == 1, (paper, line))
        item, page = pairs[0]
        out.append(dict(line=line, item=item, page=page))
    return out


def inspect_row(row, paper, anchors, docs, nodes):
    key = row["question_id"]
    title_rank = list(dict.fromkeys(r["paper"] for r in row["ranked"] if r["paper"]))
    rank = title_rank.index(paper) + 1 if paper in title_rank else None
    ctx = [x for x in row["text_pages"] if x["paper"] == paper]
    exact = [x for x in row["sources"] if x["paper"] == paper]
    rag = [x for x in row["graph_evidence"] if x["paper"] == paper]
    graph = bool(exact or rag)
    metrics = dict(
        recall5=int(bool(rank and rank <= 5)),
        recall10=int(bool(rank and rank <= 10)),
        mrr20=1 / rank if rank else 0,
        ndcg5=1 / math.log2(1 + rank) if rank and rank <= 5 else 0,
        text_context=int(bool(ctx)),
        graph_context=int(graph),
        combined_context=int(bool(ctx) or graph),
    )
    channels = row["channels"]
    check(row["passed"] and len(row["ranked"]) == channels["reranked"] == 20, key)
    check(all(channels.get(c) for c in ("dense", "bm25", "rrf")), key)
    check(("sparse" in channels) == (row["group"] != "Q2"), key)
    if row["group"] in ("Q2", "Q4"):
        check(
            not any(
                (
                    row["graph_query_attempted"],
                    row["sources"],
                    row["graph_evidence"],
                    row["graph_rag"],
                    row["projection"],
                )
            ),
            key,
        )
        check(not {"graph_query", "candidate_pages"}.intersection(channels), key)
    else:
        check(row["graph_query_attempted"] == (row["plan"] == "quantitative_query"), key)
        check(len(row["graph_evidence"]) == row["graph_rag"], key)
        check(len(row["sources"]) == channels.get("graph_query", 0), key)
        for r in row["sources"]:
            check(r["method"] == "template:source_record_lookup" and r["paper"] == paper, key)
        for r in exact + rag:
            mid = r.get("id") or r["measurement"].removeprefix("Measurement:")
            check(nodes.get(mid) == (paper, r["page"]) and r["page"] > 0, (key, mid))
    pages = {p for x in ctx for p in x["pages"]}
    joint = pages | {x["page"] for x in exact + rag}
    items = set()
    for r in ctx:
        check(r["chunk"] in {x["chunk"] for x in row["ranked"]}, key)
        m = json.loads(
            docs.execute(
                "select row_json from documents where chunk_id=?", (r["chunk"],)
            ).fetchone()[0]
        )["metadata"]
        check(m["paper_id"] == paper and m["chunk_id"] == r["chunk"], key)
        items.update(m["source_items"])
    refs = {x["page"] for x in anchors}
    flags = dict(
        first_paper=rank == 1,
        text_main_page=anchors[0]["page"] in pages,
        text_all_pages=refs <= pages,
        text_primary_item=anchors[0]["item"] in items,
        text_all_items=all(x["item"] in items for x in anchors),
        combined_main_page=anchors[0]["page"] in joint,
        combined_all_pages=refs <= joint,
        candidate_pages=bool(channels.get("candidate_pages")),
        query_route=row["graph_query_attempted"],
        query_match=bool(exact),
        rag_any=bool(row["graph_evidence"]),
        rag_target=bool(rag),
        graph_target=graph,
        other_rag_paper=len(rag) != len(row["graph_evidence"]),
    )
    return metrics, dict(
        flags=flags,
        pages=sorted(pages),
        combined=sorted(joint),
        matched_lines=[r["line"] for r in anchors if r["item"] in items],
        seconds=row["seconds"],
        projection=(row["projection"] or {}).get("status"),
    )


def main():
    check((RUN / "finished").is_file() and (RUN / "exited").is_file(), "run in progress")
    ref = d.read(REFERENCE / "anchors.json")
    a = d.sources()
    check(
        d.sha(REFERENCE / "anchors.json")
        == "04373101d2f514e53075331162e9b249a60a18d5681048d22bc8ed4d06710915",
        "anchors",
    )
    check(
        d.sha(REFERENCE / "questions.json")
        == "e406e31df20bff4b8deb1e90ed9603f48f3d65979fa483c76f3f202b8fd22ddb",
        "questions",
    )
    questions = d.read(REFERENCE / "questions.json")
    check(
        len(ref) == len({v["paper"] for v in ref.values()}) == 39 and list(ref) == list(questions),
        "roster",
    )
    inputs = {}
    timing = {}
    rows = {}
    meta = {}
    config = d.read(d.PROFILE)
    graph_manifest, node_file = d.graph_files()
    nodes = {
        r["_key"]: (r["paper_id"], json.loads(r["source_record_json"]).get("evidence_page"))
        for r in d.rows(node_file)
        if r["_label"] == "Measurement" and r.get("paper_id") in a
    }
    idx = d.ROOT / config["index"]
    catalog = idx.parent / "corpus"
    for path in (catalog, idx):
        dig = d.sha(path / "manifest.json")
        key = "index_manifest_sha256" if path == idx else "structured_manifest_sha256"
        meta[key] = dig
        name = "documents.sqlite3" if path == idx else "parents.sqlite3"
        check(d.sha(path / name) == d.read(path / "manifest.json")["artifacts_sha256"][name], name)
    projected = d.read(EXACT / "predictions.json")
    check(d.read(EXACT / "protocol.json")["questions"] == questions, "independent lookup")
    expected = None
    ledger = {}
    with connect(catalog / "parents.sqlite3") as blocks, connect(idx / "documents.sqlite3") as docs:
        for k, v in ref.items():
            ledger[k] = dict(paper=v["paper"], anchors=locate(blocks, a[v["paper"]], v), arms={})
        for mode, groups in [("text", ("Q2", "Q4")), ("graph", ("Q5", "Q6"))]:
            folder = Path((RUN / f"{mode}.log").read_text().splitlines()[0]).resolve()
            check(
                folder.parent == BASE / "Q-retrieval" and folder.name.startswith(mode + "-dev-A-"),
                mode,
            )
            protocol = d.read(folder / "protocol.json")
            profile = d.read(folder / "profile.json")
            graph = mode == "graph"
            check(
                protocol["mode"] == "dev39"
                and protocol["version"] == "v1.3"
                and protocol["graph"] == graph,
                mode,
            )
            check(not any(protocol[k] for k in ("generation", "external_calls", "fee_cny")), mode)
            check(protocol["queries"] == list(questions.values()), mode)
            if expected is None:
                expected = protocol["inputs"]
                for path, sha in expected.items():
                    check(d.sha(d.ROOT / path) == sha, path)
            check(protocol["inputs"] == expected, mode)
            binding = protocol["binding"]
            check(all(binding.get(k) == v for k, v in meta.items()), mode)
            if graph:
                check(
                    profile == config
                    and binding["graph_manifest_sha256"] == d.sha(graph_manifest)
                    and protocol["db"] == "bolt://127.0.0.1:27687",
                    mode,
                )
            else:
                check(binding == meta and protocol["db"] is None, mode)
                stripped = {
                    k: v
                    for k, v in config.items()
                    if k not in {"graph", "graph_manifest_sha256", "api_exclusions_sha256"}
                }
                check(profile == dict(stripped, graph_enabled=False), mode)
            report = d.read(folder / "report.json")
            scores = d.read(folder / "paper_metrics.json")
            check(
                report["passed"]
                and len(report["items"]) == 78
                and set(scores["groups"]) == set(groups),
                mode,
            )
            check(
                scores["script_sha256"] == d.sha(d.ROOT / "scripts/score_v13_retrieval_dev.py"),
                mode,
            )
            timing[mode] = report["seconds"]
            for name in ("report", "protocol", "profile", "paper_metrics"):
                path = folder / f"{name}.json"
                inputs[str(path.relative_to(d.ROOT))] = d.sha(path)
                if name in ("report", "protocol"):
                    check(scores[name + "_sha256"] == d.sha(path), mode)
            for j, arm in enumerate(groups):
                rows[arm] = {}
                scored = scores["groups"][arm]
                check(scored["n"] == 39 and set(scored["items"]) == set(ref), arm)
                for i, (key, v) in enumerate(ledger.items()):
                    x = report["items"][i * 2 + j]
                    check(
                        (x["position"], x["question_id"], x["group"]) == (i, key, arm)
                        and x == d.read(folder / f"{i}-{arm}.json"),
                        key,
                    )
                    metric, details = inspect_row(x, v["paper"], v["anchors"], docs, nodes)
                    check(scored["items"][key] == metric, key)
                    rows[arm][key] = x
                    v["arms"][arm] = details
                    if arm == "Q6":
                        for field in (
                            "sources",
                            "graph_evidence",
                            "ranked",
                            "text_pages",
                            "plan",
                            "channels",
                        ):
                            check(rows["Q5"][key][field] == x[field], (field, key))
                        check(
                            x["projection"]
                            == projected[key].get("projection", {"status": "outside_projection"}),
                            key,
                        )
                for k, val in scored["macro"].items():
                    check(mean(t[k] for t in scored["items"].values()) == val, k)
    summary = {}
    for arm in rows:
        details = [v["arms"][arm] for v in ledger.values()]
        counts = Counter(k for x in details for k, yes in x["flags"].items() if yes)
        summary[arm] = dict(
            n=len(details),
            counts=counts,
            median_seconds=median(x["seconds"] for x in details),
            lines_matched=sum(len(x["matched_lines"]) for x in details),
            seconds=sum(x["seconds"] for x in details),
        )
    out = BASE / "Q-retrieval-audit" / datetime.now().strftime("dev-A-%Y%m%d-%H%M%S-%f")
    out.mkdir(exist_ok=False, parents=True)
    for f in (
        Path(__file__).resolve(),
        REFERENCE / "anchors.json",
        EXACT / "predictions.json",
        graph_manifest,
    ):
        inputs[str(f.relative_to(d.ROOT))] = d.sha(f)
    data = dict(
        summary=summary,
        ledger=ledger,
        inputs=inputs,
        timing=timing,
        fee_cny=0,
        scope="A only. Post-hoc anchor diagnostics. No answer score or human page verification.",
    )
    with (out / "report.json").open("x") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(out, summary, timing)


if __name__ == "__main__":
    main()
