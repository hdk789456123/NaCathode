"""Resolve one local API snapshot for retrieval, visualization and exports."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict, StrictBool, model_validator

from backend.infrastructure.ingestion.retrieval_corpus import file_sha
from backend.infrastructure.retrieval.bound_hybrid_index import json_sha
from backend.infrastructure.retrieval.runtime import RetrievalRuntimeSettings


class RetrievalProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: Path
    index_manifest_sha256: str
    graph_enabled: StrictBool = True
    graph: Path | None = None
    graph_manifest_sha256: str | None = None
    api_exclusions_sha256: str | None = None
    embedding_model_dir: Path | None = None
    reranker: Path

    @model_validator(mode="after")
    def validate_graph(self):
        if self.graph_enabled:
            if self.graph is None or not self.graph_manifest_sha256:
                raise ValueError("Enabled graph requires a directory and manifest digest")
        elif any(x is not None for x in (self.graph, self.graph_manifest_sha256, self.api_exclusions_sha256)):
            raise ValueError("Disabled graph must not reference a snapshot")
        return self


def _manifest(directory: Path, expected: str) -> dict:
    path = directory / "manifest.json"
    if file_sha(path) != expected:
        raise ValueError(f"Retrieval manifest changed: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def apply_profile(runtime: RetrievalRuntimeSettings, path: Path) -> RetrievalRuntimeSettings:
    if any(
        (
            runtime.structured_index_dir,
            runtime.bound_hybrid_index_dir,
            runtime.graph_v2_dir,
            runtime.figure_index_dir,
            runtime.figure_evidence_path,
        )
    ):
        raise ValueError("API_RETRIEVAL_PROFILE conflicts with explicit retrieval snapshots")
    root = runtime.project_root
    profile = RetrievalProfile.model_validate_json((root / path).read_bytes())
    index = (root / profile.index).resolve()
    graph = None
    reranker = (root / profile.reranker.expanduser()).resolve()
    manifest = _manifest(index, profile.index_manifest_sha256)
    if manifest["schema"] != "bound_hybrid_index_v1" or manifest["status"] != "complete":
        raise ValueError("A complete bound hybrid index is required")
    contract = json.loads((Path(manifest["encoding_dir"]) / "contract.json").read_bytes())
    if json_sha(contract) != manifest["encoding_contract_sha256"]:
        raise ValueError("Encoding contract changed")
    chunks = Path(contract["chunk_path"])
    corpus_path = Path(contract["corpus_manifest_path"])
    corpus = _manifest(corpus_path.parent, contract["corpus_manifest_sha256"])
    structured = corpus.get("transform") == "structured_v1"
    if structured and (chunks.resolve() != corpus_path.with_name("chunk_preview.jsonl").resolve()
                       or file_sha(corpus_path.with_name("parents.sqlite3")) != corpus["artifacts_sha256"]["parents.sqlite3"]):
        raise ValueError("Structured child or parent catalog changed")
    stat = chunks.stat()
    if file_sha(chunks) != contract["chunk_file_sha256"]:
        raise ValueError("BM25 corpus changed")
    model = Path(contract["model_dir"])
    if (profile.embedding_model_dir is not None
            and (root / profile.embedding_model_dir.expanduser()).resolve() != model.resolve()):
        raise ValueError("Embedding model mismatch with encoding contract")
    if profile.graph is not None and profile.graph_manifest_sha256:
        graph = (root / profile.graph).resolve()
        graph_manifest = _manifest(graph, profile.graph_manifest_sha256)
        for name in ("nodes.jsonl", "edges.jsonl"):
            if file_sha(graph / name) != graph_manifest["output_sha256"][name]:
                raise ValueError(f"Graph snapshot changed: {name}")
    for required in (
        chunks,
        model / "config.json",
        index / "chroma/chroma.sqlite3",
        index / "documents.sqlite3",
        index / "sparse_data.npy",
        index / "sparse_indices.npy",
        index / "sparse_indptr.npy",
        reranker / "config.json",
        reranker / "model.safetensors",
    ):
        if not required.is_file():
            raise FileNotFoundError(required)
    # The bound reader verifies source, model and vector contents on first use.
    return replace(
        runtime,
        bound_hybrid_index_dir=index,
        retrieval_chunk_path=chunks,
        retrieval_chunk_stamp=(stat.st_ino, stat.st_size, stat.st_mtime_ns),
        chroma_dir=index / "chroma",
        collection_name=manifest["collection_name"],
        retrieval_mode="hybrid",
        vector_backend="chroma",
        embedding_provider="huggingface",
        embedding_model=str(model),
        embedding_device="cpu",
        embedding_max_seq_length=contract["max_length"],
        bge_sparse_enabled=True,
        bge_sparse_model=str(model),
        structured_index_dir=index if structured else None,
        structured_reranker_dir=reranker if structured else None,
        graph_v2_dir=graph,
        api_graph_pin=(profile.graph_manifest_sha256, profile.api_exclusions_sha256)
        if profile.api_exclusions_sha256 is not None else None,
        graph_retrieval_enabled=profile.graph_enabled and runtime.graph_retrieval_enabled,
        reranker_enabled=True,
        reranker_provider="huggingface",
        reranker_model=str(reranker),
        reranker_device="cpu",
        # The legacy image list is unranked. Native captions still use hybrid search.
        image_top_k=0,
    )
