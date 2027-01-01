from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.config.settings import AppSettings
from backend.infrastructure.retrieval import bound_index_store as store
from backend.infrastructure.retrieval.bound_hybrid_index import CORPUS_SCHEMA, build_encoding
from backend.infrastructure.retrieval.runtime import RetrievalRuntimeSettings


class Encoder:
    calls = []
    def __init__(self, model_dir, max_length, threads):
        pass
    def encode(self, texts):
        self.calls.extend(texts)
        dense, sparse = [], []
        for text in texts:
            if 'alpha' in text:
                dense.append([1, 0, 0])
                sparse.append({'3': 2.0})
            elif 'beta' in text:
                dense.append([0, 1, 0])
                sparse.append({'4': 1.5})
            else:
                dense.append([2**-0.5, 2**-0.5, 0])
                sparse.append({'3': 0.5, '4': 0.5})
        return {'dense': np.asarray(dense, dtype=np.float32), 'sparse': sparse, 'token_lengths': [4]*len(texts)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def encoding(tmp_path):
    corpus, model = tmp_path/'corpus', tmp_path/'model'
    corpus.mkdir()
    model.mkdir()
    source = tmp_path/'original.md'
    source.write_text('original')
    rows = []
    for i, text in enumerate(['alpha source', 'beta source', 'mixed source']):
        rows.append({'page_content': text, 'metadata': {'chunk_id': f'id-{i}', 'paper_id': f'P{i}',
                     'page': 1, 'source_completeness': 'synthetic_fixture_only', 'source_name': f'Synthetic source {i}',
                     'evidence_quote': 'Unmodified original quote.', 'c_rate': 1.0,
                     'chunk_text_sha256': hashlib.sha256(text.encode()).hexdigest(),
                     'retrieval_snapshot_schema': CORPUS_SCHEMA}})
    chunks = corpus/'chunk_preview.jsonl'
    chunks.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (corpus/'manifest.json').write_text(json.dumps({'schema': CORPUS_SCHEMA, 'chunks': 3,
        'artifacts_sha256': {'chunk_preview.jsonl': sha(chunks)}, 'inputs_sha256': {str(source): sha(source)}}))
    (model/'config.json').write_text(json.dumps({'hidden_size': 3, 'vocab_size': 10}))
    for name in ('sparse_linear.pt', 'model.safetensors', 'tokenizer_config.json'):
        (model/name).write_text('synthetic model marker')
    directory = tmp_path/'encoding'
    build_encoding(corpus, model, directory, batch_size=1, shard_size=2, max_length=10,
                   threads=1, encoder_factory=Encoder)
    return directory


@pytest.fixture
def materialized(encoding, tmp_path):
    directory = tmp_path/'index'
    store.materialize_index(encoding, directory)
    return directory


def test_native_chroma_csr_and_source_catalog_replay(materialized):
    manifest = store.validate_materialized_index(materialized)
    assert manifest['rows'] == 3 and manifest['status'] == 'complete'
    assert manifest['quality_certified'] is False and manifest['model_calls'] == 0
    Encoder.calls = []
    index = store.BoundHybridIndex(materialized, encoder_factory=Encoder)
    dense = index.search('alpha query', top_k=3, channel='dense')
    assert [d.metadata['chunk_id'] for d in dense] == ['id-0', 'id-2', 'id-1']
    sparse = index.search('alpha query', top_k=3, channel='sparse')
    assert [d.metadata['chunk_id'] for d in sparse] == ['id-0', 'id-2']
    assert [d.metadata['retrieval_score'] for d in sparse] == [4.0, 1.0]
    assert Encoder.calls == ['alpha query']  # both retrieval legs share query encoding
    assert sparse[0].metadata['c_rate'] == 1.0
    assert sparse[0].metadata['evidence_quote'] == 'Unmodified original quote.'
    assert index.search('  ', top_k=2, channel='dense') == []


def test_materialization_can_resume_without_loading_an_encoder(materialized):
    manifest = json.loads((materialized/'manifest.json').read_text())
    Encoder.calls = []
    assert store.materialize_index(Path(manifest['encoding_dir']), materialized, resume=True) == manifest
    assert Encoder.calls == []


def test_partial_encoding_is_rejected_before_creating_collection(encoding, tmp_path, monkeypatch):
    manifest = json.loads((encoding/'encoding_manifest.json').read_text())
    manifest['encoding_complete'] = False
    (encoding/'encoding_manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(store, '_client', lambda path: pytest.fail('partial encoding must not open Chroma'))
    with pytest.raises(ValueError, match='complete bound encoding'):
        store.materialize_index(encoding, tmp_path/'index')
    assert not (tmp_path/'index').exists()


@pytest.mark.parametrize('kind', ['sparse', 'catalog', 'dense', 'extra_dense'])
def test_content_tampering_cannot_pass_replay_even_with_refreshed_artifact_sha(materialized, kind):
    manifest = json.loads((materialized/'manifest.json').read_text())
    if kind == 'sparse':
        data = np.load(materialized/'sparse_data.npy')
        data[0] += 1
        np.save(materialized/'sparse_data.npy', data)
        manifest['artifacts_sha256']['sparse_data.npy'] = sha(materialized/'sparse_data.npy')
    elif kind == 'catalog':
        with sqlite3.connect(materialized/'documents.sqlite3') as db:
            row = json.loads(db.execute('SELECT row_json FROM documents WHERE row_index=0').fetchone()[0])
            row['metadata']['evidence_quote'] = 'Fabricated quote'
            db.execute('UPDATE documents SET row_json=? WHERE row_index=0', (json.dumps(row),))
        manifest['artifacts_sha256']['documents.sqlite3'] = sha(materialized/'documents.sqlite3')
    else:
        collection = store._client(materialized/'chroma').get_collection(manifest['collection_name'], embedding_function=None)
        collection.upsert(ids=['id-0' if kind == 'dense' else 'extra'], embeddings=[[0., 0., 1.]],
                          metadatas=[{'row_index': 0, 'chunk_text_sha256': 'wrong'}])
    (materialized/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        store.validate_materialized_index(materialized)


def test_live_service_rejects_changed_query_weights_or_source_corpus(materialized):
    index = store.BoundHybridIndex(materialized, encoder_factory=Encoder)
    index.search('alpha', top_k=1, channel='dense')
    Path(index.contract['chunk_path']).write_text('changed')
    with pytest.raises(ValueError, match='BM25 corpus changed'):
        index.search('alpha', top_k=1, channel='dense')


def test_live_service_rejects_changed_local_weights(materialized):
    index = store.BoundHybridIndex(materialized, encoder_factory=Encoder)
    (Path(index.contract['model_dir'])/'sparse_linear.pt').write_text('changed')
    with pytest.raises(ValueError, match='query model changed'):
        index.search('alpha', top_k=1, channel='sparse')


def test_existing_materialization_is_not_overwritten(materialized):
    manifest = json.loads((materialized/'manifest.json').read_text())
    before = (materialized/'manifest.json').read_bytes()
    with pytest.raises(FileExistsError):
        store.materialize_index(Path(manifest['encoding_dir']), materialized)
    assert (materialized/'manifest.json').read_bytes() == before


def test_runtime_channels_use_explicit_bound_index_and_reject_drift(materialized, monkeypatch):
    from backend.infrastructure.retrieval.dense import search_dense_candidates
    from backend.infrastructure.retrieval.sparse import search_sparse_candidates
    index = store.BoundHybridIndex(materialized, encoder_factory=Encoder)
    monkeypatch.setattr(store, '_load_index', lambda *args: index)
    runtime = SimpleNamespace(bound_hybrid_index_dir=materialized, top_k=2,
        processed_dir=Path(index.contract['chunk_path']).parent, embedding_model=index.contract['model_dir'],
        bge_sparse_enabled=True, bge_sparse_model=index.contract['model_dir'])
    assert search_dense_candidates('alpha', runtime, top_k=1)[0].metadata['chunk_id'] == 'id-0'
    assert search_sparse_candidates('beta', runtime, top_k=1)[0].metadata['chunk_id'] == 'id-1'
    runtime.bge_sparse_model = 'wrong-model'
    with pytest.raises(ValueError, match='sparse model differs'):
        search_sparse_candidates('beta', runtime, top_k=1)


def test_explicit_missing_index_does_not_silently_fall_back(tmp_path):
    from backend.infrastructure.retrieval.dense import search_dense_candidates
    from backend.infrastructure.retrieval.sparse import search_sparse_candidates
    runtime = SimpleNamespace(bound_hybrid_index_dir=tmp_path/'missing', top_k=1)
    with pytest.raises(FileNotFoundError):
        search_dense_candidates('alpha', runtime, top_k=1)
    with pytest.raises(FileNotFoundError):
        search_sparse_candidates('alpha', runtime, top_k=1)


def test_opt_in_setting_is_off_by_default_and_resolves_under_project_root(tmp_path):
    settings = AppSettings(_env_file=None, project_root=tmp_path)
    assert settings.bound_hybrid_index_dir is None
    settings = AppSettings(_env_file=None, project_root=tmp_path, bound_hybrid_index_dir=Path('index'))
    assert RetrievalRuntimeSettings.from_app_settings(settings).bound_hybrid_index_dir == tmp_path/'index'


def test_functional_smoke_entry_exercises_real_native_index_and_retrieval_service(materialized, monkeypatch, tmp_path):
    from scripts import smoke_bound_hybrid_index as cli
    index = store.BoundHybridIndex(materialized, encoder_factory=Encoder)
    monkeypatch.setattr(store, '_load_index', lambda *args: index)
    # A Python audit hook cannot be removed; test the hook in the actual subprocess
    # CLI fixture and avoid installing a permanent hook into the shared pytest host.
    monkeypatch.setattr(cli.sys, 'addaudithook', lambda hook: None)
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'TOKENIZERS_PARALLELISM'):
        monkeypatch.setenv(key, 'test-placeholder')
    out = tmp_path/'smoke'
    assert cli.main(['--index-dir', str(materialized), '--out-dir', str(out)]) == 0
    result = json.loads((out/'smoke.json').read_text())
    assert len(result['queries']) == 4 and result['qa_evaluated'] is False
    assert all(row['workflow_documents'] and row['citations'] > 0 for row in result['queries'])
    assert result['quality_certified'] is False


@pytest.fixture
def api_profile(materialized, tmp_path):
    graph = tmp_path / "graph"
    graph.mkdir()
    outputs = {}
    for name in ("nodes.jsonl", "edges.jsonl"):
        (graph / name).write_text("{}\n")
        outputs[name] = sha(graph / name)
    (graph / "manifest.json").write_text(json.dumps({"output_sha256": outputs}))
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "graph": "graph", "graph_manifest_sha256": sha(graph / "manifest.json"),
        "index": "index", "index_manifest_sha256": sha(materialized / "manifest.json"),
        "reranker": "model",
    }))
    return AppSettings(_env_file=None, project_root=tmp_path, api_retrieval_profile=profile.name,
                       processed_dir=Path("writable"))


def test_full_profile_resolves_all_channels_without_redirecting_exports(api_profile, tmp_path, monkeypatch):
    from backend.config.containers import Container
    from backend.infrastructure.retrieval.hybrid import search_hybrid_candidates

    runtime = Container(api_profile).retrieval_runtime
    assert runtime.processed_dir == tmp_path / "writable"
    assert runtime.retrieval_chunk_path == tmp_path / "corpus/chunk_preview.jsonl"
    assert runtime.bound_hybrid_index_dir == tmp_path / "index"
    assert runtime.graph_v2_dir == tmp_path / "graph"
    assert runtime.collection_name == "registry_bge_m3"
    assert runtime.embedding_model == runtime.bge_sparse_model == str(tmp_path / "model")
    assert runtime.reranker_enabled and runtime.bge_sparse_enabled and runtime.graph_retrieval_enabled
    assert runtime.reranker_device == "cpu"
    index = store.BoundHybridIndex(runtime.bound_hybrid_index_dir, encoder_factory=Encoder)
    monkeypatch.setattr(store, "_load_index", lambda *args: index)
    docs = search_hybrid_candidates(query="beta", dense_query="beta", runtime=runtime, top_k=2)
    assert docs[0].metadata["chunk_id"] == "id-1"
    assert not runtime.processed_dir.exists()


@pytest.mark.parametrize("file", [
    "index/manifest.json", "graph/manifest.json", "graph/nodes.jsonl", "graph/edges.jsonl",
    "encoding/contract.json", "corpus/chunk_preview.jsonl",
])
def test_full_profile_refuses_mixed_snapshots(api_profile, file, tmp_path):
    from backend.config.containers import Container

    path = tmp_path / file
    if file == "encoding/contract.json":
        path.write_text(json.dumps({**json.loads(path.read_text()), "max_length": 999}))
    else:
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed"):
        _ = Container(api_profile).retrieval_runtime


def test_full_profile_refuses_missing_reranker(api_profile, tmp_path):
    from backend.config.containers import Container

    (tmp_path / "model/model.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        _ = Container(api_profile).retrieval_runtime


def test_api_profile_does_not_leak_into_isolated_eval_or_override_development(tmp_path):
    from backend.config.containers import Container

    settings = AppSettings(_env_file=None, project_root=tmp_path,
                           api_retrieval_profile="profile.json", structured_index_dir=Path("dev"))
    assert RetrievalRuntimeSettings.from_app_settings(settings).structured_index_dir == tmp_path / "dev"
    with pytest.raises(ValueError, match="conflicts"):
        _ = Container(settings).retrieval_runtime
    legacy = Container(settings.model_copy(update={"api_retrieval_profile": ""})).retrieval_runtime
    assert legacy.structured_index_dir == tmp_path / "dev"
    assert legacy.retrieval_chunk_path is None


def test_profile_bm25_only_rejects_corpus_replaced_after_startup(api_profile):
    from backend.config.containers import Container
    from backend.infrastructure.retrieval.bm25 import search_bm25_candidates

    runtime = Container(api_profile).retrieval_runtime
    assert search_bm25_candidates("alpha", runtime, top_k=1)[0].metadata["chunk_id"] == "id-0"
    runtime.retrieval_chunk_path.write_text("{}\n")
    with pytest.raises(ValueError, match="BM25 corpus changed"):
        search_bm25_candidates("alpha", runtime, top_k=1)


def test_registry_citations_keep_separate_chunks_on_one_page_without_changing_legacy():
    from langchain_core.documents import Document

    from backend.infrastructure.retrieval.citations import build_citations

    for modality in ("text", "table", "figure_caption", "equation"):
        metadata = dict(source_name="paper", paper_id="P1", page=2, doi="10.123/sample",
                        modality=modality, retrieval_snapshot_schema=CORPUS_SCHEMA)
        docs = [Document(page_content="excerpt", metadata={**metadata, "chunk_id": identity})
                for identity in ["one", "two", "one"]]
        citations = build_citations(docs)
        assert [(c.get("paper_id"), c.get("chunk_id"), c.get("doi")) for c in citations] == [
            ("P1", "one", "10.123/sample"), ("P1", "two", "10.123/sample")
        ]
        for doc in docs:
            doc.metadata.pop("retrieval_snapshot_schema")
        assert len(build_citations(docs)) == 1


def test_api_profile_missing_file_fails_for_any_project_root(tmp_path):
    from backend.config.containers import Container

    settings = AppSettings(_env_file=None, project_root=tmp_path, api_retrieval_profile="missing.json")
    with pytest.raises(FileNotFoundError):
        _ = Container(settings).retrieval_runtime


def test_profile_explicitly_disables_graph_even_when_env_enables_it(api_profile, tmp_path):
    from backend.config.containers import Container

    path = tmp_path / "profile.json"
    profile = json.loads(path.read_bytes())
    del profile["graph"], profile["graph_manifest_sha256"]
    profile["graph_enabled"] = False
    path.write_text(json.dumps(profile))
    (tmp_path / "graph").rename(tmp_path / "unavailable")
    runtime = Container(api_profile.model_copy(update={"graph_retrieval_enabled": True})).retrieval_runtime
    assert runtime.graph_v2_dir is None and not runtime.graph_retrieval_enabled
    assert runtime.bound_hybrid_index_dir == tmp_path / "index"


@pytest.mark.parametrize("extra", [
    {}, {"graph": "graph"}, {"graph_enabled": False, "graph": "graph"},
    {"graph_enabled": False, "graph_manifest_sha256": "abc"}, {"graph_enabled": "false"},
])
def test_inconsistent_graph_profile_fails_closed(extra):
    from backend.infrastructure.retrieval.profile import RetrievalProfile

    with pytest.raises(ValueError):
        RetrievalProfile(index="index", index_manifest_sha256="sha", reranker="model", **extra)


def test_builder_needs_only_model_files_and_no_existing_index(api_profile, tmp_path):
    from scripts.structured_full_index import resolve_build_model

    path = tmp_path / "profile.json"
    profile = json.loads(path.read_bytes())
    profile.update(embedding_model_dir="model", index="not-built-yet")
    path.write_text(json.dumps(profile))
    tokenizer = tmp_path / "model/tokenizer.json"
    tokenizer.write_text("{}")
    assert resolve_build_model(tmp_path, path) == tmp_path / "model"
    tokenizer.unlink()
    with pytest.raises(FileNotFoundError):
        resolve_build_model(tmp_path, path)


def test_runtime_refuses_different_build_model(api_profile, tmp_path):
    from backend.config.containers import Container

    path = tmp_path / "profile.json"
    profile = json.loads(path.read_bytes())
    profile["embedding_model_dir"] = "another-model"
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="Embedding model mismatch"):
        _ = Container(api_profile).retrieval_runtime
