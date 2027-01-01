"""Offline handoff of reviewed structured text to the extraction runner."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from backend.infrastructure.ingestion.llm_extraction.router import Chunk, has_performance_signal
from backend.infrastructure.ingestion.llm_extraction.runner import PaperInput
from backend.infrastructure.ingestion.llm_extraction.structured_context import build_context

DEFAULT_CORPUS = Path(__file__).resolve().parents[4] / "outputs/indices/structured-rc3/corpus"


def load_structured_inputs(
    directory: Path, paper_ids: set[str], *, enrich: bool = False, pdf_sources=None
) -> list[PaperInput]:
    """Read one hash-bound snapshot. Restrict evidence to the selected paper's text.

    The parent, embedding prefix, figure descriptions and pending table rows are
    retrieval context only. Keep the child ID so a graph edge resolves to its page.
    """
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    if (
        not paper_ids
        or manifest["transform"] != "structured_v1"
        or not paper_ids <= manifest["papers"].keys()
    ):
        raise ValueError("missing selection or incompatible structured snapshot")
    path = directory / "chunk_preview.jsonl"
    digest = hashlib.sha256()
    chunks: dict[str, list[Chunk]] = defaultdict(list)
    counts: Counter[str] = Counter()
    context_rows: dict[str, list[dict]] = defaultdict(list)
    seen = set()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            meta = row["metadata"]
            paper = meta["paper_id"]
            counts[paper] += 1
            if paper not in paper_ids:
                continue
            child = meta["chunk_id"]
            if not child or child in seen or not meta.get("parent_id"):
                raise ValueError("missing or duplicate structured identity")
            seen.add(child)
            if (
                hashlib.sha256(row["page_content"].encode()).hexdigest()
                != meta["chunk_text_sha256"]
            ):
                raise ValueError("changed structured child")
            if enrich:
                context_rows[paper].append(meta)
            if pdf_sources is not None:
                src = pdf_sources[paper]
                if meta["source_sha256"] != src["sha256"]:
                    raise ValueError("PDF and MinerU source mismatch")
                if (
                    meta["modality"] not in ("text", "table")
                    or not 1 <= meta["page"] <= src["pages"]
                ):
                    continue
                if meta["modality"] == "table" and not (
                    meta.get("measurement_eligible") and meta.get("numeric_use_allowed")
                ):
                    continue
            elif meta["modality"] != "text":
                continue
            if set(meta["review_flags"]) - {"lexical_ligature_repaired"}:
                continue
            if (
                meta.get("numeric_use_allowed") is False
                or meta.get("measurement_eligible") is False
            ):
                continue
            text = meta["normalized_text"]
            if text and pdf_sources is not None:
                chunks[paper].append(
                    Chunk(paper, meta["page"], meta["modality"], text, source_id=child)
                )
            elif text and has_performance_signal(text):
                chunks[paper].append(
                    Chunk(paper, len(chunks[paper]), "text", text, source_id=child)
                )
    if digest.hexdigest() != manifest["artifacts_sha256"][path.name]:
        raise ValueError("changed structured corpus")
    if counts != manifest["papers"] or counts.total() != manifest["chunks"]:
        raise ValueError("structured corpus count mismatch")
    selected = []
    for paper in sorted(paper_ids):
        context = build_context(paper, context_rows[paper]) if enrich else None
        selected.append(
            PaperInput(
                paper,
                "",
                title=context.title if context else "",
                structured_chunks=tuple(chunks[paper]),
                guidance=context,
            )
        )
    return selected
