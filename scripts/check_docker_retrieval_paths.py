"""Check only file visibility and manifest bindings in a temporary offline container."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

BASE_IMAGE = "public.ecr.aws/docker/library/python:3.11-slim"
RELEASE = Path("outputs/indices/structured-rc3")
GRAPH = Path("outputs/stage4-v6/neo4j-g3-rc1")
PROFILE = Path("config/retrieval-full.json")
EXCLUSIONS = Path("config/pdf-extraction-exclusions.json")
REGISTRY = Path("data/processed/corpus_registry.jsonl")
SCRIPT = Path("scripts/check_docker_retrieval_paths.py")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def metadata(path, digest=None, *, canonical=False):
    raw = path.read_bytes()
    obj = json.loads(raw)
    if canonical:
        raw = json.dumps(
            obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    if digest is not None:
        require(hashlib.sha256(raw).hexdigest() == digest, f"manifest digest mismatch: {path}")
    return obj


def present(path):
    if not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK):
        raise FileNotFoundError(path)


def inspect_paths(root):
    """Read JSON manifests only. Payloads, database files and weights are stat'ed."""
    profile = metadata(root / PROFILE)
    corpus = root / RELEASE / "corpus"
    index = root / RELEASE / "index"
    enc = root / RELEASE / "encoding"
    graph = root / GRAPH
    require(
        profile["graph_enabled"] is True
        and root / profile["graph"] == graph
        and root / profile["index"] == index,
        "unexpected release paths",
    )
    idx = metadata(index / "manifest.json", profile["index_manifest_sha256"])
    require(
        idx["schema"] == "bound_hybrid_index_v1" and idx["status"] == "complete", "incomplete index"
    )
    materialization = metadata(
        index / "materialization_contract.json",
        idx["materialization_contract_sha256"],
        canonical=True,
    )
    require(
        all(
            materialization[k] == idx[k]
            for k in ("encoding_dir", "encoding_manifest_sha256", "encoding_contract_sha256")
        ),
        "materialization differs",
    )
    require(Path(idx["encoding_dir"]) == enc, "absolute encoding path differs")
    encoding = metadata(enc / "encoding_manifest.json", idx["encoding_manifest_sha256"])
    contract = metadata(enc / "contract.json", idx["encoding_contract_sha256"], canonical=True)
    require(
        encoding["encoding_complete"] is True
        and encoding["contract_sha256"] == idx["encoding_contract_sha256"],
        "incomplete encoding",
    )
    require(
        Path(contract["corpus_manifest_path"]) == corpus / "manifest.json"
        and Path(contract["chunk_path"]) == corpus / "chunk_preview.jsonl",
        "absolute corpus paths differ",
    )
    source = metadata(corpus / "manifest.json", contract["corpus_manifest_sha256"])
    require(
        source["transform"] == "structured_v1"
        and source["chunks"]
        == idx["rows"]
        == contract["total_chunks"]
        == encoding["total_chunks"]
        > 0,
        "row count mismatch",
    )
    snapshot = metadata(graph / "manifest.json", profile["graph_manifest_sha256"])
    excluded = metadata(root / EXCLUSIONS, profile["api_exclusions_sha256"])
    require(
        snapshot["index_manifest_sha256"] == profile["index_manifest_sha256"]
        and snapshot["structured_manifest_sha256"] == contract["corpus_manifest_sha256"]
        and snapshot["excluded"] == excluded,
        "graph binding differs",
    )
    present(root / REGISTRY)
    for directory, names in (
        (
            index,
            (
                "chroma/chroma.sqlite3",
                "documents.sqlite3",
                "sparse_data.npy",
                "sparse_indices.npy",
                "sparse_indptr.npy",
            ),
        ),
        (corpus, ("parents.sqlite3", "chunk_preview.jsonl")),
        (graph, ("candidate_pages.jsonl", "edges.jsonl", "nodes.jsonl")),
    ):
        for name in names:
            present(directory / name)
    offset = 0
    for part in encoding["shards"]:
        require(part["path"] == f"shards/{offset:09d}", "unexpected shard path")
        folder = enc / part["path"]
        shard = metadata(folder / "manifest.json", part["manifest_sha256"])
        require(
            shard["start"] == offset < shard["stop"]
            and shard["contract_sha256"] == idx["encoding_contract_sha256"],
            "unexpected shard interval or version",
        )
        offset = shard["stop"]
        names = ("dense.npy", "sparse.jsonl", "documents.jsonl", "token_lengths.json")
        require(set(shard["artifacts_sha256"]) == set(names), "unexpected shard file list")
        for name in names:
            present(folder / name)
    require(offset == idx["rows"], "missing shards")
    embed = Path(profile["embedding_model_dir"]).expanduser()
    rank = Path(profile["reranker"]).expanduser()
    require(embed.resolve() == Path(contract["model_dir"]), "model path differs")
    for name in contract["model_files_sha256"]:
        present(embed / name)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
        present(rank / name)
    return dict(
        scope="paths_and_manifests_only",
        collection=idx["collection_name"],
        rows=offset,
        shards=len(encoding["shards"]),
        embedding_files=len(contract["model_files_sha256"]),
        graph=snapshot["version"],
        excluded=sorted(excluded),
        corpus_complete=snapshot["corpus_complete"],
    )


def paths(root, home):
    hub = home / ".cache/huggingface/hub"
    # Each snapshot contains relative symlinks into its own model's blobs directory.
    return [
        root / p
        for p in (
            SCRIPT,
            PROFILE,
            EXCLUSIONS,
            REGISTRY,
            RELEASE / "corpus",
            RELEASE / "index",
            RELEASE / "encoding",
            GRAPH,
        )
    ] + [hub / "models--BAAI--bge-m3", hub / "models--BAAI--bge-reranker-v2-m3"]


def command(root, home, uid, gid):
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--pull=never",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--user={uid}:{gid}",
        "--workdir",
        str(root),
        "--env",
        f"HOME={home}",
    ]
    for path in paths(root, home):
        cmd.extend(["--mount", f"type=bind,src={path},dst={path},readonly"])
    return [*cmd, BASE_IMAGE, "python", "-I", "-B", str(SCRIPT), "--inside"]


def main():
    root = Path(__file__).resolve().parents[1]
    home = Path.home()
    if sys.argv[1:] == ["--inside"]:
        mounts = paths(root, home)
        require(all(os.statvfs(p).f_flag & os.ST_RDONLY for p in mounts), "a mount is writable")
        report = inspect_paths(root)
        print(json.dumps(dict(report, read_only_mounts=len(mounts), python=sys.version.split()[0])))
        return
    require(not sys.argv[1:], "run without options from the local checkout")
    # Absolute bind paths must refer to this machine, not a remote Docker host.
    endpoint = (
        os.environ.get("DOCKER_HOST")
        or subprocess.check_output(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True
        ).strip()
    )
    require(endpoint.startswith("unix://"), "local Docker socket required")
    expected = inspect_paths(root)
    report = json.loads(
        subprocess.check_output(command(root, home, os.getuid(), os.getgid()), text=True)
    )
    require(all(report.get(k) == v for k, v in expected.items()), "container and host disagree")
    print(json.dumps(dict(report, host_agrees=True, image=BASE_IMAGE), indent=2))


if __name__ == "__main__":
    main()
