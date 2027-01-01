"""Compare the frozen A graph with an isolated metadata overlay. No generation."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path

from langchain_core.documents import Document

from backend.domain.citation import Citation
from backend.infrastructure.ingestion.llm_extraction.protocol import method_hints, recover_protocol
from backend.infrastructure.ingestion.llm_extraction.schemas import (
    CONDITION_FIELDS,
    MeasurementRecord,
)
from backend.infrastructure.ingestion.llm_extraction.structured_input import load_structured_inputs
from backend.infrastructure.ingestion.publication_metadata import attach_title, source_titles
from backend.infrastructure.research.verification import _local_verification_documents
from backend.infrastructure.retrieval.citations import build_graph_citations
from backend.infrastructure.retrieval.graph_retrieval import retrieve_graph_context
from backend.infrastructure.retrieval.structured_search import (
    expand,
    fuse,
    search_query,
    source_citations,
)
from backend.workflows.research.contracts import RetrievedContext
from scripts.check_structured_a import (
    AppSettings,
    RetrievalRuntimeSettings,
    RetrievalService,
    check_example,
    file_sha,
    guard,
    questions,
)

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "outputs/eval/v1.1/P1-calibration"


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def prepare(output):
    src = DIR / "shared-qa-v12/graphs/E2"
    corpus = DIR / "seven-review/corpus"
    if (
        file_sha(src / "nodes.jsonl")
        != "60809ba306c5e78d5afbac9ab459b84c4a553dc7f2bc3c7dfb912e43ab7b39c6"
        or file_sha(src / "edges.jsonl")
        != "401ebe8426e97942d2e7cdee1ba294efed5c2dd9695664942c7bf3f5f32d931c"
        or file_sha(corpus / "chunk_preview.jsonl")
        != "5a5bd72cfffa92159bbab0eb736e5dbb388dc7b629f9cd71fe76731d84f76efe"
    ):
        raise ValueError("A input changed")
    nodes = list(map(json.loads, (src / "nodes.jsonl").read_bytes().splitlines()))
    allowed = {n["_key"] for n in nodes if n["_label"] == "Publication"}
    if len(allowed) != 40 or allowed != set(
        json.loads((corpus / "manifest.json").read_bytes())["papers"]
    ):
        raise ValueError("paper scope mismatch")
    candidates = source_titles(corpus)
    inputs = load_structured_inputs(corpus, allowed)
    chunks = {p.paper_id: p.structured_chunks for p in inputs}
    dest = output / "graph"
    dest.mkdir()
    changes = {}
    proposed = []
    for n in nodes:
        if n["_label"] == "Publication" and attach_title(n, candidates.get(n["_key"])):
            changes[n["_key"]] = candidates[n["_key"]]
        if n["_label"] == "Measurement":
            r = MeasurementRecord.model_validate_json(n["source_record_json"])
            if n["paper_id"] != r.paper_id or r.paper_id not in allowed:
                raise ValueError("wrong source")
            hits = [
                c for c in chunks[r.paper_id] if r.evidence_quote and r.evidence_quote in c.text
            ]
            if len(hits) != 1:
                continue
            candidate = recover_protocol(r, hits[0].text)
            delta = {
                k: getattr(candidate, k)
                for k in CONDITION_FIELDS
                if getattr(candidate, k) != getattr(r, k)
            }
            if delta:
                proposed.append(
                    dict(
                        paper=r.paper_id,
                        measurement=n["id"],
                        child=hits[0].chunk_id,
                        fields=delta,
                        quote=candidate.evidence_quote,
                    )
                )
    save(output / "headings.json", changes)
    save(output / "condition_proposals.json", proposed)
    with (dest / "nodes.jsonl").open("x") as writer:
        for node in nodes:
            writer.write(json.dumps(node, ensure_ascii=False) + "\n")
    shutil.copyfile(src / "edges.jsonl", dest / "edges.jsonl")
    print("aliases", sorted(changes), "condition proposals", len(proposed), flush=True)
    return src, dest, allowed


def runtime(graph, **kwargs):
    settings = AppSettings(
        _env_file=None,
        project_root=ROOT,
        graph_retrieval_enabled=True,
        graph_v2_dir=graph,
        graph_entity_linking_enabled=False,
        figure_evidence_path=None,
        retrieval_mode="hybrid",
        **kwargs,
    )
    return RetrievalRuntimeSettings.from_app_settings(settings)


def score(rt, examples, out):
    rows = []
    for q in examples:
        ctx = retrieve_graph_context(q["question"], rt)
        docs = ctx.evidence_documents if ctx else []
        eligible = _local_verification_documents(RetrievedContext(graph_rag=ctx))
        cites = [Citation.model_validate(c) for c in build_graph_citations(docs)]
        ref = q["expected_record"]
        paper = q["provenance"]["paper_id"]

        def target(d, paper=paper, q=q):
            m = d.metadata
            return m["paper_id"] == paper and m["value"] == q["expected_value"]

        def matched(d, ref=ref, target=target):
            m = d.metadata
            return (
                target(d)
                and m["property"] == ref["property"]
                and m["unit"] == ref["unit"]
                and m["material"] == ref["material"]
                and all(
                    m["conditions"].get(k) == v
                    for k, v in ref["conditions"].items()
                    if v is not None and k in CONDITION_FIELDS
                )
            )

        if any(d.metadata["paper_id"] != paper for d in docs):
            raise ValueError("wrong paper")
        if len(cites) != len(docs) or any(
            c.measurement_id != d.metadata["measurement_id"]
            or c.missing_conditions != d.metadata.get("missing_conditions")
            for c, d in zip(cites, docs, strict=True)
        ):
            raise ValueError("citation mismatch")
        rows.append(
            dict(
                id=q["id"],
                paper=paper,
                target=any(map(target, docs)),
                eligible=any(map(target, eligible)),
                exact_fields=any(map(matched, eligible)),
                measurements=[d.metadata["measurement_id"] for d in docs],
                values=[d.metadata["value"] for d in docs],
                candidates=[d.metadata["value"] for d in eligible],
                missing=[c.missing_conditions for c in cites],
                states=[c.sample_state for c in cites],
            )
        )
    save(out, rows)
    stats = {k: sum(r[k] for r in rows) for k in ("target", "eligible", "exact_fields")}
    print(out.name, stats, "measurements", sum(len(r["values"]) for r in rows), flush=True)
    return rows


def review(rows, graph, out):
    # Retrieve methods by paper and exact sample, without looking up target answers.
    records = {
        n["id"]: MeasurementRecord.model_validate_json(n["source_record_json"])
        for n in map(json.loads, (graph / "nodes.jsonl").read_bytes().splitlines())
        if n["_label"] == "Measurement"
    }
    texts = [
        c["metadata"]
        for c in map(
            json.loads, (DIR / "seven-review/corpus/chunk_preview.jsonl").read_bytes().splitlines()
        )
    ]
    result = []
    for r in rows:
        for identity, missing in zip(r["measurements"], r["missing"], strict=True):
            if missing:
                record = records[identity]
                result.append(
                    dict(
                        id=r["id"],
                        paper=record.paper_id,
                        measurement=identity,
                        sample=record.material_mention,
                        quote=record.evidence_quote,
                        missing=missing,
                        methods=method_hints(record, texts, set(missing)),
                    )
                )
    save(out / "review.json", result)


class Replay:
    """Rebuild only the frozen ranking stage. Use real expansion and downstream code."""

    def __init__(self, catalog):
        self.catalog = catalog
        self.chunks = {
            c["metadata"]["chunk_id"]: Document(**c)
            for c in map(
                json.loads,
                (DIR / "seven-review/corpus/chunk_preview.jsonl").read_bytes().splitlines(),
            )
        }

    def retrieve(self, *, query, **kwargs):
        ch = {k: [self.chunks[i] for i in ids] for k, ids in self.channels.items()}
        merged = fuse([ch[k] for k in ("dense", "sparse", "bm25")])
        if [d.metadata["chunk_id"] for d in merged] != self.channels["rrf"] or set(
            self.channels["rrf"]
        ) != set(self.channels["reranked"]):
            raise ValueError("inconsistent channel ranks")
        docs = expand(self.catalog, ch["reranked"], query=search_query(query), budget=4096)
        return RetrievedContext(
            documents=docs, citations=source_citations(docs), retrieved_by_tool=ch
        )


def joint(service, examples, rows, allowed, out, saved=None):
    counts = {"source": 0, "anchor": 0, "first": 0, "measurements": 0, "max_chars": 0}
    with (out / "joint.jsonl").open("x") as f:
        for q, row in zip(examples, rows, strict=True):
            if saved is not None:
                service.structured.channels = saved[q["id"]]["channels"]
            result = check_example(service, q, allowed)
            ids = result.get("graph_measurements", [])
            if sorted(ids) != sorted(row["measurements"]):
                raise ValueError("joint retrieval disagrees")
            counts["measurements"] += len(ids)
            counts["max_chars"] = max(counts["max_chars"], result["evidence_chars"])
            quote = q["provenance"]["quote"]
            pattern = (
                r"(?<![\d.])"
                + r"\s*".join(map(re.escape, str(q["expected_value"])))
                + r"(?:\.0+)?(?!\d|\.\d)"
            )
            (match,) = re.finditer(pattern, quote)
            anchor = quote[max(0, match.start() - 40) : match.end() + 40]
            ranks = [
                i
                for i, m in enumerate(result["expanded"], 1)
                if m["paper"] == row["paper"] and anchor in m["text"]
            ]
            counts["source"] += any(m["paper"] == row["paper"] for m in result["expanded"])
            counts["anchor"] += bool(ranks)
            counts["first"] += 1 in ranks
            result["anchor_rank"] = min(ranks, default=0)
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            print(q["id"], result["evidence_chars"], flush=True)
    save(out / "summary.json", counts)
    print(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reranker", type=Path)
    modes.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    sys.addaudithook(guard)
    out = args.output
    out.mkdir(parents=True)
    examples = questions(ROOT)
    src, dest, allowed = prepare(out)
    score(runtime(src), examples, out / "original.json")
    rows = score(runtime(dest), examples, out / "overlay.json")
    review(rows, dest, out)
    if args.replay:
        saved = DIR / "seven-review/retrieval.jsonl"
        if file_sha(saved) != "fa643ea777e3b91af350ea584bfdef59af261a73461584dab416088b4dcb6ae4":
            raise ValueError("rank snapshot changed")
        ranks = {r["id"]: r for r in map(json.loads, saved.read_bytes().splitlines())}
        if set(ranks) != {q["id"] for q in examples}:
            raise ValueError("question scope mismatch")
        db = DIR / "seven-review/corpus/parents.sqlite3"
        if file_sha(db) != "ab5b85d096a15b6fe0d27a0e799174f78171d91b71b35102bd7780ddc2560bcf":
            raise ValueError("parent snapshot changed")
        catalog = sqlite3.connect(db.as_uri() + "?immutable=1&mode=ro", uri=True)
        try:
            service = RetrievalService(
                runtime(dest, structured_index_dir=DIR / "seven-review/index")
            )
            service.structured = Replay(catalog)
            joint(service, examples, rows, allowed, out, ranks)
        finally:
            catalog.close()
    if args.reranker:
        index = out / "index"
        shutil.copytree(DIR / "seven-review/index", index)
        service = RetrievalService(
            runtime(dest, structured_index_dir=index, structured_reranker_dir=args.reranker)
        )
        joint(service, examples, rows, allowed, out)


if __name__ == "__main__":
    main()
