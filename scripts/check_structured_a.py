"""A-only prompt and offline fallback check. No model API or generated answer scoring."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from backend.config.settings import AppSettings
from backend.domain.chat import TaskType
from backend.infrastructure.ingestion.retrieval_corpus import canonical, file_sha
from backend.infrastructure.research.answering import AnswerService
from backend.infrastructure.research.retrieval import RetrievalService
from backend.infrastructure.retrieval.runtime import RetrievalRuntimeSettings
from backend.workflows.research.policies.evidence import EvidencePolicyDecision
from scripts.structured_a_index import FREEZE


def guard(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise RuntimeError("network forbidden")


def questions(root):
    folder = root / "outputs/eval/v1.1"
    freeze = folder / "P1/search_freeze.json"
    source = folder / "P3/dev/dev.jsonl"
    if (
        file_sha(freeze) != FREEZE
        or file_sha(source) != json.loads(freeze.read_bytes())["question_file"]
    ):
        raise ValueError("A input changed")
    data = list(map(json.loads, source.read_bytes().splitlines()))
    if len(data) != 39 or any(r["split"] != "dev" or r["provenance"]["pool"] != "A" for r in data):
        raise ValueError("only A development questions are permitted")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "index", "model", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    sys.addaudithook(guard)
    examples = questions(args.root)
    settings = AppSettings(
        _env_file=None,
        project_root=args.root.resolve(),
        structured_index_dir=args.index.resolve(),
        structured_reranker_dir=args.model.resolve(),
        structured_evidence_chars=4096,
        structured_evidence_tokens=None,
        graph_retrieval_enabled=False,
        retrieval_mode="hybrid",
    )
    service = RetrievalService(RetrievalRuntimeSettings.from_app_settings(settings))
    allowed = set(
        json.loads((args.root / "outputs/eval/v1.1/P1/search_freeze.json").read_bytes())["papers"]
    )
    corpus = Path(service.structured.index.contract["corpus_manifest_path"])
    manifest = json.loads(corpus.read_bytes())
    if set(manifest["papers"]) != allowed or len(allowed) != 40:
        raise ValueError("expected frozen A-only index")
    with args.output.open("x") as f:
        for example in examples:
            result = check_example(service, example, allowed)
            f.write(canonical(result) + "\n")
            f.flush()
            print(result["id"], len(result["expanded"]), result["elapsed"], flush=True)


def _source_pages_match(document, citations):
    # A graph measurement can share its source child with a text hit. Its
    # provenance is checked separately and cannot supply a missing text page.
    m = document.metadata
    pages = {
        c.page
        for c in citations
        if c.measurement_id is None
        and c.chunk_id == m["chunk_id"]
        and c.paper_id == m["paper_id"]
    }
    return bool(pages) and pages == set(m["context_pages"])


def check_example(service, example, allowed):
    plan = SimpleNamespace(task_type=TaskType.FACT_QA, sub_tasks=[])
    answer = AnswerService(None, enable_llm=False)
    query = example["question"]
    start = time.monotonic()
    ctx = service.retrieve(query=query, plan=plan)
    result = dict(
        id=example["id"],
        elapsed=time.monotonic() - start,
        channels={
            k: [d.metadata["chunk_id"] for d in docs] for k, docs in ctx.retrieved_by_tool.items()
        },
        expanded=[
            dict(
                child=d.metadata["chunk_id"],
                paper=d.metadata["paper_id"],
                parent=d.metadata["parent_id"],
                condition_mentions=d.metadata["condition_mentions"],
                items=d.metadata["context_items"],
                pages=d.metadata["context_pages"],
                text=d.page_content,
            )
            for d in ctx.documents
        ],
        citations=[c.model_dump(exclude_none=True) for c in ctx.citations],
    )
    prompt = answer._build_messages(
        query=query,
        plan=plan,
        retrieved=ctx,
        messages=[],
        memory_context="",
        evidence_policy=EvidencePolicyDecision.from_payload(None),
        mcp_observations=[],
    )
    text = prompt[-1].content
    if (
        not ctx.documents
        or not ctx.citations
        or query not in text
        or any(
            " ".join(d.page_content.split()) not in " ".join(text.split()) for d in ctx.documents
        )
        or any(
            d.metadata["paper_id"] not in allowed
            for docs in ctx.retrieved_by_tool.values()
            for d in docs
        )
        or any(not _source_pages_match(d, ctx.citations) for d in ctx.documents)
        or any(
            (c.modality == "figure_caption" and not c.figure_group_id)
            or (c.modality == "table" and not c.table_id)
            for c in ctx.citations
        )
    ):
        raise ValueError("evidence handoff incomplete")
    if ctx.graph_rag:
        ids = {d.metadata.get("measurement_id") for d in ctx.graph_rag.evidence_documents} - {None}
        bindings = {
            (c.measurement_id, c.paper_id, c.chunk_id)
            for c in ctx.citations if c.measurement_id
        }
        expected = {
            (m["measurement_id"], m.get("paper_id"), m.get("chunk_id"))
            for d in ctx.graph_rag.evidence_documents
            if (m := d.metadata).get("measurement_id")
        }
        if bindings != expected or any(key not in text for key in ids):
            raise ValueError("missing graph measurement provenance")
        result["graph_measurements"] = sorted(ids)
    result["prompt_chars"] = len(text)
    result["evidence_chars"] = sum(len(d.page_content) for d in ctx.documents)
    draft = answer.answer(query=query, plan=plan, retrieved=ctx, messages=[])
    if not draft.text or not draft.result or result["evidence_chars"] > 4096:
        raise ValueError("offline answer or evidence budget check failed")
    result["offline_answer_chars"] = len(draft.text)
    result["model_calls"] = 0
    return result


if __name__ == "__main__":
    main()
