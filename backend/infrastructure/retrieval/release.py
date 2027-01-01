"""Check the data used by a formal workflow before any model requests."""

import hashlib
import json
from pathlib import Path

from backend.infrastructure.ingestion.llm_extraction.pdf_input import PDF_VERSION as CONTEXT_VERSION
from backend.infrastructure.ingestion.llm_extraction.runner import POSTPROCESS_VERSION
from backend.infrastructure.ingestion.llm_extraction.structured_input import DEFAULT_CORPUS
from backend.infrastructure.ingestion.retrieval_corpus import file_sha
from backend.infrastructure.retrieval.bound_hybrid_index import json_sha
from backend.infrastructure.retrieval.candidate_pages import NAME as CANDIDATE_PAGES
from backend.infrastructure.retrieval.candidate_pages import supported_measurement_policy


def require_release(index: Path | None, graph: Path | None = None) -> dict:
    """The research protocol always requires full coverage."""
    return _require_release(index, graph)


def _require_release(index, graph, *, api_runtime=None):
    if not index:
        raise ValueError("Formal retrieval requires the full structured index")
    manifest = json.loads((index / "manifest.json").read_bytes())
    if manifest.get("status") != "complete" or manifest.get("schema") != "bound_hybrid_index_v1":
        raise ValueError("Incomplete structured index")
    contract = json.loads((Path(manifest["encoding_dir"]) / "contract.json").read_bytes())
    source = DEFAULT_CORPUS / "manifest.json"
    if (
        json_sha(contract) != manifest["encoding_contract_sha256"]
        or Path(contract["corpus_manifest_path"]).resolve() != source.resolve()
        or contract["corpus_manifest_sha256"] != file_sha(source)
    ):
        raise ValueError("Index is not bound to the current full structured corpus")
    corpus = json.loads(source.read_bytes())
    if (
        corpus.get("transform") != "structured_v1"
        or corpus.get("chunks") != contract["total_chunks"]
    ):
        raise ValueError("Structured corpus mismatch")
    for name in ("parents.sqlite3", "chunk_preview.jsonl"):
        if file_sha(DEFAULT_CORPUS / name) != corpus["artifacts_sha256"][name]:
            raise ValueError(f"Changed structured artifact: {name}")
    if (
        Path(contract["chunk_path"]).resolve() != (DEFAULT_CORPUS / "chunk_preview.jsonl").resolve()
        or contract["chunk_file_sha256"] != corpus["artifacts_sha256"]["chunk_preview.jsonl"]
    ):
        raise ValueError("Index child binding mismatch")
    binding = {
        "structured_manifest_sha256": contract["corpus_manifest_sha256"],
        "index_manifest_sha256": file_sha(index / "manifest.json"),
    }
    if graph is not None:
        path = graph / "manifest.json"
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        record = json.loads(raw)
        if (
            record.get("structured_manifest_sha256") != binding["structured_manifest_sha256"]
            or record.get("structured_context_version") != CONTEXT_VERSION
            or record.get("postprocess_version") != POSTPROCESS_VERSION
            or (api_runtime is None and record.get("corpus_complete") is not True)
            or not supported_measurement_policy(record)
        ):
            raise ValueError("Graph is not bound to the current complete extraction")
        artifacts = ["nodes.jsonl", "edges.jsonl"]
        if CANDIDATE_PAGES in record["output_sha256"]:
            artifacts.append(CANDIDATE_PAGES)
        for name in artifacts:
            if file_sha(graph / name) != record["output_sha256"][name]:
                raise ValueError(f"Changed graph artifact: {name}")
        if api_runtime is not None:
            binding["api_coverage"] = _check_api_coverage(api_runtime, record, digest, binding)
        binding["graph_manifest_sha256"] = digest
    return binding


def require_runtime(runtime):
    if not runtime.structured_index_dir:
        raise ValueError("Formal retrieval requires the full structured index")
    if runtime.graph_retrieval_enabled and not runtime.graph_v2_dir:
        raise ValueError("Graph retrieval enabled without a bound graph")
    if runtime.graph_retrieval_enabled:
        return require_release(runtime.structured_index_dir, runtime.graph_v2_dir)
    return require_release(runtime.structured_index_dir)


def _check_api_coverage(runtime, record, digest, binding):
    """Allow exactly the approved PDF omissions on the pinned local API snapshot."""
    graph_pin, exclusions_pin = runtime.api_graph_pin
    root = runtime.project_root
    raw = (root / "config/pdf-extraction-exclusions.json").read_bytes()
    excluded = json.loads(raw)
    if (
        digest != graph_pin
        or hashlib.sha256(raw).hexdigest() != exclusions_pin
        or not isinstance(excluded, dict)
        or not excluded
        or record.get("excluded") != excluded
        or record.get("corpus_complete") is not False
        or record.get("measurement_policy") != "pdf_direct"
        or record.get("index_manifest_sha256") != binding["index_manifest_sha256"]
    ):
        raise ValueError("Graph API release or exclusion manifest mismatch")
    with (root / "data/processed/corpus_registry.jsonl").open(encoding="utf8") as f:
        eligible = {
            row["paper_id"]: row["sha256"]
            for row in map(json.loads, f)
            if not row.get("duplicate_of")
            and row.get("parse_status") == "done"
            and row.get("screen_label") == "cathode_research"
        }
    if not excluded.items() <= eligible.items():
        raise ValueError("Graph exclusion differs from registered PDFs")
    expected = eligible.keys() - excluded.keys()
    papers = set()
    count = 0
    with (runtime.graph_v2_dir / "nodes.jsonl").open(encoding="utf8") as f:
        for node in map(json.loads, f):
            if node["_label"] == "Publication":
                papers.add(node["_key"])
            if node["_label"] == "Measurement":
                if node["paper_id"] not in expected or node.get("data_origin") != "pdf_model":
                    raise ValueError("Graph measurement outside approved PDF scope")
                count += 1
    if papers != expected or count != record["measurements_pdf"]:
        raise ValueError("Graph coverage differs from registered PDFs")
    return dict(
        included=len(papers),
        eligible=len(eligible),
        excluded=sorted(excluded),
        corpus_complete=False,
    )


def require_api_runtime(runtime):
    if not getattr(runtime, "api_graph_pin", None) or not runtime.graph_retrieval_enabled:
        return require_runtime(runtime)
    if not runtime.graph_v2_dir:
        raise ValueError("Graph retrieval enabled without a bound graph")
    return _require_release(runtime.structured_index_dir, runtime.graph_v2_dir, api_runtime=runtime)
