"""Synthetic manifests only. No Docker daemon, downloads, or real release needed."""

import json
from hashlib import sha256

import pytest

from scripts import check_docker_retrieval_paths as probe


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def create(root):
    base = root / "outputs/indices/structured-rc3"
    graph = root / "outputs/stage4-v6/neo4j-g3-rc1"
    enc = base / "encoding"
    corpus = base / "corpus"
    index = base / "index"
    embed = root / "embed"
    rank = root / "rank"
    cfg = root / "config"
    put(root / "data/processed/corpus_registry.jsonl", {})
    excluded = {"synthetic": "digest"}
    ex = put(cfg / "pdf-extraction-exclusions.json", excluded)
    for p in [
        corpus / "parents.sqlite3",
        corpus / "chunk_preview.jsonl",
        index / "chroma/chroma.sqlite3",
        *[
            index / a
            for a in [
                "documents.sqlite3",
                "sparse_data.npy",
                "sparse_indices.npy",
                "sparse_indptr.npy",
            ]
        ],
        *[
            embed / a
            for a in [
                "config.json",
                "pytorch_model.bin",
                "sparse_linear.pt",
                "tokenizer_config.json",
            ]
        ],
        *[
            rank / a
            for a in ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
        ],
        *[graph / a for a in ["candidate_pages.jsonl", "edges.jsonl", "nodes.jsonl"]],
    ]:
        put(p, {})
    ch = put(corpus / "manifest.json", dict(transform="structured_v1", chunks=1))
    model_files = {p.name: "stub" for p in embed.iterdir()}
    contract = put(
        enc / "contract.json",
        dict(
            corpus_manifest_sha256=ch,
            corpus_manifest_path=str(corpus / "manifest.json"),
            chunk_path=str(corpus / "chunk_preview.jsonl"),
            model_dir=str(embed),
            model_files_sha256=model_files,
            total_chunks=1,
        ),
    )
    shard = enc / "shards/000000000"
    names = ["dense.npy", "sparse.jsonl", "documents.jsonl", "token_lengths.json"]
    for name in names:
        put(shard / name, {})
    sh = put(
        shard / "manifest.json",
        dict(
            start=0, stop=1, contract_sha256=contract, artifacts_sha256=dict.fromkeys(names, "stub")
        ),
    )
    eh = put(
        enc / "encoding_manifest.json",
        dict(
            contract_sha256=contract,
            encoding_complete=True,
            total_chunks=1,
            shards=[dict(path="shards/000000000", manifest_sha256=sh)],
        ),
    )
    mh = put(
        index / "materialization_contract.json",
        dict(encoding_dir=str(enc), encoding_manifest_sha256=eh, encoding_contract_sha256=contract),
    )
    ih = put(
        index / "manifest.json",
        dict(
            schema="bound_hybrid_index_v1",
            status="complete",
            collection_name="test",
            rows=1,
            encoding_dir=str(enc),
            encoding_manifest_sha256=eh,
            encoding_contract_sha256=contract,
            materialization_contract_sha256=mh,
        ),
    )
    gh = put(
        graph / "manifest.json",
        dict(
            index_manifest_sha256=ih,
            structured_manifest_sha256=ch,
            excluded=excluded,
            version="fixture",
            corpus_complete=False,
        ),
    )
    put(
        cfg / "retrieval-full.json",
        dict(
            index=str(index.relative_to(root)),
            index_manifest_sha256=ih,
            graph_enabled=True,
            graph=str(graph.relative_to(root)),
            graph_manifest_sha256=gh,
            api_exclusions_sha256=ex,
            embedding_model_dir=str(embed),
            reranker=str(rank),
        ),
    )


def test_visibility_does_not_open_payload_or_imply_runtime_acceptance(tmp_path):
    create(tmp_path)
    report = probe.inspect_paths(tmp_path)
    assert report["rows"] == report["shards"] == 1
    assert report["excluded"] == ["synthetic"]
    assert report["scope"] == "paths_and_manifests_only"


@pytest.mark.parametrize(
    "file",
    [
        "index/chroma/chroma.sqlite3",
        "encoding/shards/000000000/dense.npy",
        "corpus/parents.sqlite3",
        "index/sparse_data.npy",
    ],
)
def test_missing_required_file(tmp_path, file):
    create(tmp_path)
    (tmp_path / "outputs/indices/structured-rc3" / file).unlink()
    with pytest.raises(FileNotFoundError):
        probe.inspect_paths(tmp_path)


@pytest.mark.parametrize("file", ["embed/pytorch_model.bin", "rank/model.safetensors"])
def test_dangling_weight_link(tmp_path, file):
    create(tmp_path)
    p = tmp_path / file
    p.unlink()
    p.symlink_to("../../blobs/missing")
    with pytest.raises(FileNotFoundError):
        probe.inspect_paths(tmp_path)


@pytest.mark.parametrize(
    "file",
    [
        "config/pdf-extraction-exclusions.json",
        "outputs/stage4-v6/neo4j-g3-rc1/manifest.json",
        "outputs/indices/structured-rc3/encoding/contract.json",
        "outputs/indices/structured-rc3/encoding/shards/000000000/manifest.json",
    ],
)
def test_snapshot_changes_block_probe(tmp_path, file):
    create(tmp_path)
    put(tmp_path / file, {})
    with pytest.raises(ValueError, match="digest"):
        probe.inspect_paths(tmp_path)


def test_container_has_only_offline_read_only_mounts(tmp_path):
    cmd = probe.command(tmp_path, tmp_path / "home", 501, 20)
    assert "--pull=never" in cmd and "--network=none" in cmd and "--read-only" in cmd
    assert "--rm" in cmd and "--env-file" not in cmd and "--user=501:20" in cmd
    mounts = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--mount"]
    assert mounts and all(m.endswith(",readonly") and ".env" not in m for m in mounts)
    assert all(f"src={tmp_path}," not in m and "docker.sock" not in m for m in mounts)
