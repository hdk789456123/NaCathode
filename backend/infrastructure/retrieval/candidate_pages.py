"""Route a hybrid query to source pages without indexing model-generated facts."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from backend.infrastructure.ingestion.structured_corpus import normalize

NAME = "candidate_pages.jsonl"


def supported_measurement_policy(manifest):
    if manifest.get("measurement_policy") == "pdf_direct":
        count = manifest.get("measurements_pdf")
        return manifest.get("grounded_only") is False and type(count) is int and count > 0
    return "measurement_policy" not in manifest and manifest.get("grounded_only") is True


def write_candidate_pages(directory: Path, records):
    hints = {
        (normalize(r.material_mention).strip(), r.paper_id, r.evidence_page)
        for r in records
        if (r.model_row is not None or (r.review and r.review.level == "medium"))
        and r.evidence_page
        and r.material_mention.strip()
    }
    path = directory / NAME
    with path.open("x", encoding="utf-8") as handle:
        for sample, paper, page in sorted(hints):
            handle.write(
                json.dumps(dict(sample=sample, paper=paper, page=page), ensure_ascii=False) + "\n"
            )
    return path


def bind_candidate_pages(graph, corpus_digest, documents, *, api_manifest_sha256=None):
    """Bind only to a released graph and the same structured corpus."""
    if not graph:
        return {}
    source = (graph / "manifest.json").read_bytes()
    manifest = json.loads(source)
    expected = manifest.get("output_sha256", {}).get(NAME)
    if not expected:
        return {}
    from backend.infrastructure.ingestion.llm_extraction.pdf_input import PDF_VERSION
    from backend.infrastructure.ingestion.llm_extraction.runner import POSTPROCESS_VERSION

    raw = (graph / NAME).read_bytes()
    if (
        manifest.get("structured_manifest_sha256") != corpus_digest
        or manifest.get("postprocess_version") != POSTPROCESS_VERSION
        or manifest.get("structured_context_version") != PDF_VERSION
        or not supported_measurement_policy(manifest)
        or (manifest.get("corpus_complete") is not True and api_manifest_sha256 is None)
        or (
            api_manifest_sha256 is not None
            and hashlib.sha256(source).hexdigest() != api_manifest_sha256
        )
        or hashlib.sha256(raw).hexdigest() != expected
    ):
        raise ValueError("candidate pages do not match the released graph and corpus")
    labels = defaultdict(set)
    for line in raw.splitlines():
        hint = json.loads(line)
        labels[hint["paper"], hint["page"]].add(hint["sample"])
    result = defaultdict(list)
    for doc in documents:
        meta = doc.metadata
        for sample in labels.get((meta["paper_id"], meta.get("page")), ()):
            result[sample].append(doc)
    return dict(result)
