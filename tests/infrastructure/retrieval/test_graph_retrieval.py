from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document

from backend.infrastructure.retrieval.graph_retrieval import retrieve_graph_context
from backend.infrastructure.retrieval.runtime import RetrievalRuntimeSettings
from backend.workflows.research.contracts import GraphRAGContext


def _runtime(project_root: Path, *, graph_retrieval_enabled: bool) -> RetrievalRuntimeSettings:
    if graph_retrieval_enabled:
        for file in ("nodes.jsonl", "edges.jsonl"):
            (project_root / file).touch()
    return RetrievalRuntimeSettings(
        graph_v2_dir=project_root,
        project_root=project_root,
        data_dir=(project_root / "data/raw").resolve(),
        processed_dir=(project_root / "data/processed").resolve(),
        vector_backend="chroma",
        collection_name="nacathode_kg",
        chroma_dir=(project_root / "vector_store/chroma").resolve(),
        milvus_uri="http://localhost:19530",
        embedding_provider="huggingface",
        embedding_model="BAAI/bge-m3",
        embedding_device="cpu",
        top_k=4,
        retrieval_mode="hybrid",
        hybrid_alpha=0.6,
        bm25_k1=1.5,
        bm25_b=0.75,
        reranker_enabled=False,
        reranker_provider="huggingface",
        reranker_model="BAAI/bge-reranker-v2-m3",
        hyde_enabled=False,
        multimodal_enabled=True,
        image_index_path=(project_root / "data/processed/image_index.jsonl").resolve(),
        image_embedding_provider="huggingface",
        image_embedding_model="OFA-Sys/chinese-clip-vit-base-patch16",
        image_top_k=2,
        image_score_weight=0.35,
        openai_api_key="",
        openai_base_url="",
        chat_primary_provider="none",
        chat_primary_model="",
        vision_primary_provider="",
        vision_primary_model="",
        graph_retrieval_enabled=graph_retrieval_enabled,
        graph_retrieval_top_k=4,
    )


def test_retrieve_graph_context_normalizes_native_payload(monkeypatch, tmp_path) -> None:
    runtime = _runtime(tmp_path, graph_retrieval_enabled=True)

    def fake_graph_rag_retrieve(
        query: str,
        *,
        graph_dir: Path,
        top_k: int,
        **kwargs,
    ):
        assert query == "NASICON capacity"
        assert graph_dir == tmp_path
        assert top_k == 4
        return (
            [
                Document(page_content="知识图谱检索结果：\nNa3V2(PO4)3 --[has_property]--> 118 mAh g-1"),
                Document(page_content="相关材料社区概览：\n- 社区 #1: NASICON 材料容量稳定"),
            ],
            [" ", 1, "  Na3V2(PO4)3  ", "NASICON"],
            ["", None, "  社区 #1: NASICON 材料容量稳定  "],
        )

    monkeypatch.setattr("backend.infrastructure.graph.v2_retrieval.graph_v2_retrieve", fake_graph_rag_retrieve)

    assert retrieve_graph_context("NASICON capacity", runtime) == GraphRAGContext(
        entities=["Na3V2(PO4)3", "NASICON"],
        community_summaries=["社区 #1: NASICON 材料容量稳定"],
        graph_context="知识图谱检索结果：\nNa3V2(PO4)3 --[has_property]--> 118 mAh g-1\n\n相关材料社区概览：\n- 社区 #1: NASICON 材料容量稳定",
    )


def test_retrieve_graph_context_returns_none_when_disabled() -> None:
    runtime = _runtime(Path("/tmp/sib"), graph_retrieval_enabled=False)

    assert retrieve_graph_context("anything", runtime) is None


def test_retrieve_graph_context_returns_none_when_payload_empty_after_normalization(monkeypatch, tmp_path) -> None:
    runtime = _runtime(tmp_path, graph_retrieval_enabled=True)

    def fake_graph_rag_retrieve(
        query: str,
        *,
        graph_dir: Path,
        top_k: int,
        **kwargs,
    ):
        assert query == "anything"
        assert graph_dir == tmp_path
        assert top_k == 4
        return (
            [Document(page_content=" "), Document(page_content="\n\t")],
            [None, "", "  ", 123],
            [None, "\t", 456],
        )

    monkeypatch.setattr("backend.infrastructure.graph.v2_retrieval.graph_v2_retrieve", fake_graph_rag_retrieve)

    assert retrieve_graph_context("anything", runtime) is None


def test_retrieve_graph_context_swallows_native_failures_and_logs_warning(monkeypatch, caplog, tmp_path) -> None:
    runtime = _runtime(tmp_path, graph_retrieval_enabled=True)

    def raise_graph_error(*args, **kwargs):
        raise RuntimeError("graph failed")

    monkeypatch.setattr("backend.infrastructure.graph.v2_retrieval.graph_v2_retrieve", raise_graph_error)

    with caplog.at_level(logging.WARNING):
        assert retrieve_graph_context("anything", runtime) is None

    assert any(
        record.levelno == logging.WARNING and record.getMessage() == "GraphRAG retrieval failed"
        for record in caplog.records
    )


def test_retrieve_graph_context_tolerates_none_entities_or_summaries(monkeypatch, tmp_path) -> None:
    runtime = _runtime(tmp_path, graph_retrieval_enabled=True)

    def fake_graph_rag_retrieve(
        query: str,
        *,
        graph_dir: Path,
        top_k: int,
        **kwargs,
    ):
        assert query == "NASICON capacity"
        assert graph_dir == tmp_path
        assert top_k == 4
        return (
            [Document(page_content="知识图谱检索结果：\nNa3V2(PO4)3")],
            None,
            ["  社区 #1: NASICON 材料容量稳定  "],
        )

    monkeypatch.setattr("backend.infrastructure.graph.v2_retrieval.graph_v2_retrieve", fake_graph_rag_retrieve)

    assert retrieve_graph_context("NASICON capacity", runtime) == GraphRAGContext(
        entities=[],
        community_summaries=["社区 #1: NASICON 材料容量稳定"],
        graph_context="知识图谱检索结果：\nNa3V2(PO4)3",
    )


def test_graph_rag_context_is_empty_ignores_whitespace_entries() -> None:
    payload = GraphRAGContext(
        entities=["   "],
        community_summaries=["\t"],
        graph_context=" \n ",
    )

    assert payload.is_empty() is True
