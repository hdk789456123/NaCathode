"""Verify a complete bound index and exercise local retrieval without QA models.

Fixed queries are functional checks only: no qrels or QA accuracy results.
Only the local reranker location is read from the profile for structured snapshots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--reranker-dir", type=Path)
    args = parser.parse_args(argv)
    if args.out_dir.exists():
        raise FileExistsError("smoke output must be a new directory")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    attempts = []
    def guard(event, event_args):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            attempts.append(event)
            raise RuntimeError("bound index smoke is offline-only")
    sys.addaudithook(guard)
    from backend.domain.chat import TaskType
    from backend.infrastructure.eval.workflow_protocol import IsolatedAppSettings
    from backend.infrastructure.research.planning import PlanSchema
    from backend.infrastructure.research.retrieval import FormalRetrievalService, RetrievalService
    from backend.infrastructure.retrieval.bound_index_store import runtime_index
    from backend.infrastructure.retrieval.loader import source_completeness
    from backend.infrastructure.retrieval.runtime import RetrievalRuntimeSettings

    manifest = json.loads((args.index_dir / "manifest.json").read_text())
    contract = json.loads((Path(manifest["encoding_dir"]) / "contract.json").read_text())
    corpus = json.loads(Path(contract["corpus_manifest_path"]).read_bytes())
    structured = corpus.get("transform") == "structured_v1"
    reranker = None
    if structured:
        reranker = args.reranker_dir or Path(
            json.loads((ROOT / "config/retrieval-full.json").read_bytes())["reranker"]
        )
        reranker = reranker.expanduser().resolve()
        if not reranker.is_dir():
            raise ValueError("local structured reranker required")
    settings = IsolatedAppSettings(_env_file=None, project_root=ROOT,
        processed_dir=Path(contract["chunk_path"]).parent, bound_hybrid_index_dir=args.index_dir.resolve(),
        embedding_text_provider="huggingface", embedding_text_model=contract["model_dir"],
        embedding_device="cpu", embedding_max_seq_length=contract["max_length"],
        bge_sparse_enabled=True, bge_sparse_model=contract["model_dir"], retrieval_mode="hybrid", top_k=8,
        structured_index_dir=args.index_dir.resolve() if structured else None,
        structured_reranker_dir=reranker,
        multimodal_enabled=False, image_top_k=0, reranker_enabled=structured, hyde_enabled=False,
        graph_retrieval_enabled=False, mcp_enabled=False, memory_enabled=False, langsmith_tracing=False,
        chat_primary_provider="none", chat_fast_provider="none", chat_judge_provider="none")
    runtime = RetrievalRuntimeSettings.from_app_settings(settings)
    service = FormalRetrievalService(runtime) if structured else RetrievalService(runtime)
    index = None if structured else runtime_index(runtime)
    plan = PlanSchema(task_type=TaskType.FACT_QA, sub_tasks=["retrieve"], retrieval_focus=["text", "table"],
                             expected_output_format="text", entities=[])
    records = []
    queries = ["Na3V2(PO4)3 rate capability", "P2 O3 layered oxide capacity retention",
               "Prussian blue sodium ion cycling", "普鲁士蓝正极材料在1C倍率下的容量保持率"]
    for query in queries:
        started = time.monotonic()
        retrieved = service.retrieve(query=query, plan=plan)
        channels = retrieved.retrieved_by_tool
        if structured:
            if not all(channels.get(k) for k in ("dense", "sparse", "bm25", "rrf", "reranked")):
                raise ValueError("missing structured hybrid retrieval channel")
            dense, sparse = channels["dense"][:5], channels["sparse"][:5]
            cited = {(c.paper_id, c.chunk_id, c.page) for c in retrieved.citations}
            for doc in retrieved.documents:
                m = doc.metadata
                if (not m.get("parent_id") or not m.get("parent_pages")
                        or m.get("reranker_score") is None
                        or any((m["paper_id"], m["chunk_id"], p) not in cited for p in m["parent_pages"])):
                    raise ValueError("missing parent, rerank score or source citation")
        else:
            dense = index.search(query, top_k=5, channel="dense")
            sparse = index.search(query, top_k=5, channel="sparse")
        if not dense or not retrieved.documents or not retrieved.citations:
            raise ValueError("functional retrieval returned no source documents/citations")
        records.append({"query": query, "seconds": time.monotonic() - started,
            "channel_counts": {k: len(v) for k, v in channels.items()},
            "dense": [d.metadata["chunk_id"] for d in dense], "sparse": [d.metadata["chunk_id"] for d in sparse],
            "workflow_documents": [{"chunk_id": d.metadata["chunk_id"], "paper_id": d.metadata["paper_id"],
                "page": d.metadata["page"], "text_sha256": d.metadata["chunk_text_sha256"],
                "parent_id": d.metadata.get("parent_id"), "parent_pages": d.metadata.get("parent_pages"),
                "reranker_score": d.metadata.get("reranker_score"),
                "source_completeness": source_completeness(d.metadata)} for d in retrieved.documents],
            "citations": len(retrieved.citations), "graph_absent": retrieved.graph_rag is None})
    if attempts:
        raise RuntimeError("network access was attempted during functional smoke")
    result = {"schema": "bound_index_functional_smoke_v1", "status": "completed",
        "index_dir": str(args.index_dir.resolve()), "total_indexed_chunks": manifest["rows"],
        "index_manifest_sha256": hashlib.sha256((args.index_dir / "manifest.json").read_bytes()).hexdigest(),
        "queries": records, "network_attempts": attempts, "model_api_calls": 0,
        "local_embedding_inference": True, "device": "cpu", "training": False,
        "qa_evaluated": False, "relevance_evaluated": False, "quality_certified": False,
        "structured": structured, "reranker_dir": str(reranker) if reranker else None,
        "scope": "dense/sparse/BM25/citation functional smoke; not S4 or scientific validation"}
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "smoke.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "completed", "rows": manifest["rows"], "queries": len(records), "quality_certified": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
