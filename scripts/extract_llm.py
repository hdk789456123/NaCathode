"""Extract from a bound structured corpus. Preview with --paper P005 --dry-run.

PDF measurements are written to predictions.jsonl in outputs/runs/<run_id>/.
The grounded subset file is retained for historical tooling and is empty for PDF runs.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.infrastructure.ingestion.llm_extraction.cache import ResponseCache  # noqa: E402
from backend.infrastructure.ingestion.llm_extraction.client import (  # noqa: E402
    CacheOnlyClient,
    ExtractionClient,
    OpenAICompatibleBackend,
)
from backend.infrastructure.ingestion.llm_extraction.config import ExtractionSettings  # noqa: E402
from backend.infrastructure.ingestion.llm_extraction.router import (  # noqa: E402
    pack_batches,
)
from backend.infrastructure.ingestion.llm_extraction.runner import (  # noqa: E402
    ExtractionRunner,
    PaperInput,
    build_user_prompt,
    load_prompt,
    route_input,
    write_run_outputs,
)
from backend.infrastructure.ingestion.llm_extraction.structured_context import (
    CONTEXT_VERSION,  # noqa: E402
)
from backend.infrastructure.ingestion.llm_extraction.structured_input import (  # noqa: E402
    DEFAULT_CORPUS,
    load_structured_inputs,
)

CHARS_PER_TOKEN = 3.5  # rough average for English scientific text


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _implementation_fingerprint() -> str:
    """Identify the actual extraction code, including an uncommitted local checkout."""
    digest = hashlib.sha256()
    directory = PROJECT_ROOT / "backend/infrastructure/ingestion/llm_extraction"
    paths = sorted(directory.glob("*.py")) + [
        directory / "prompts/extract_pdf_v3.md",
        directory.parent / "numeric_evidence.py",
        directory.parent / "text_normalization.py",
        PROJECT_ROOT / "backend/domain/measurement_protocol.py",
        PROJECT_ROOT / "backend/infrastructure/graph/condition_backfill.py",
        PROJECT_ROOT / "scripts/extract_llm.py",
    ]
    for path in paths:
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _titles() -> dict[str, str]:
    path = PROJECT_ROOT / "outputs/paper/tables/literature_master.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["paper_id"]: row.get("title", "") for row in csv.DictReader(handle)}


def resolve_papers(args: argparse.Namespace) -> list[PaperInput]:
    selection = list(dict.fromkeys(args.paper))
    return load_structured_inputs(
        args.structured_corpus,
        set(selection[: args.limit or None]),
        enrich=not args.body_only,
    )


def dry_run(
    papers: list[PaperInput], settings: ExtractionSettings, modalities: frozenset[str]
) -> None:
    system_chars = len(load_prompt(settings.prompt_version))
    total_batches = total_chars = 0
    for paper in papers:
        routing = route_input(paper)
        chunks = [chunk for chunk in routing.chunks if chunk.modality in modalities]
        batches = pack_batches(paper.paper_id, chunks, char_budget=settings.batch_char_budget)
        chars = sum(
            len(build_user_prompt(routing.context, batch)) + system_chars for batch in batches
        )
        total_batches += len(batches)
        total_chars += chars
        print(
            f"{paper.paper_id}: chunks={len(chunks)} batches={len(batches)} routed={routing.routed_ratio:.0%}"
        )
    tokens = total_chars / CHARS_PER_TOKEN
    print(
        f"\n{len(papers)} papers, {total_batches} calls, ~{tokens / 1e6:.2f}M input tokens "
        f"(+ output ~{total_batches * 800 / 1e6:.2f}M est.)"
    )
    if settings.price_input_per_mtok:
        cost = (
            tokens / 1e6 * settings.price_input_per_mtok
            + total_batches * 800 / 1e6 * settings.price_output_per_mtok
        )
        print(f"estimated cost ≈ ¥{cost:.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gold-split", choices=["dev", "test"])
    parser.add_argument("--paper", action="append", default=[])
    parser.add_argument("--structured-corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--body-only", action="store_true", help="Structured context ablation only")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--modalities", choices=["text"], default="text")
    parser.add_argument("--model", default=None, help="override EXTRACTION_MODEL")
    parser.add_argument("--prompt-version", default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--run-name", default="run")
    cache_mode = parser.add_mutually_exclusive_group()
    cache_mode.add_argument("--no-cache", action="store_true")
    cache_mode.add_argument(
        "--cache-only",
        action="store_true",
        help="reprocess cached responses only; misses are marked incomplete without network calls",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-file", type=Path, help="Dedicated Bailian job directory")
    parser.add_argument("--batch-action", choices=["plan", "submit", "collect", "import"])
    parser.add_argument(
        "--batch-budget-micro", type=int, default=0, help="Authorized micro-CNY for this job only"
    )
    args = parser.parse_args(argv)
    if bool(args.batch_file) != bool(args.batch_action) or (
        args.batch_file and (args.cache_only or args.no_cache or args.dry_run)
    ):
        parser.error("Use --batch-file and --batch-action together without cache or dry-run flags")

    settings = ExtractionSettings(_env_file=str(PROJECT_ROOT / ".env"))  # type: ignore[call-arg]
    overrides = {
        key: value
        for key, value in {
            "model": args.model,
            "prompt_version": args.prompt_version,
            "concurrency": args.concurrency,
        }.items()
        if value is not None
    }
    settings = settings.model_copy(update=overrides)
    modalities = frozenset(item.strip() for item in args.modalities.split(",") if item.strip())

    if args.gold_split:
        if args.paper:
            parser.error("choose either --gold-split or --paper")
        with (PROJECT_ROOT / "data/gold/papers.csv").open(encoding="utf-8-sig") as handle:
            args.paper = [
                row["paper_id"] for row in csv.DictReader(handle) if row["split"] == args.gold_split
            ]
    if not args.paper or args.limit < 0:
        parser.error("select structured papers with --paper and a non-negative limit")
    manifest_path = args.structured_corpus / "manifest.json"
    if not manifest_path.is_file():
        parser.error(f"structured snapshot is incomplete: {manifest_path}")
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if args.expected_manifest_sha256 and args.expected_manifest_sha256 != digest:
        parser.error("structured snapshot changed between rounds")
    source = {"structured_manifest_sha256": digest}
    if not args.body_only:
        source["structured_context_version"] = CONTEXT_VERSION
    from backend.infrastructure.ingestion.llm_extraction import pdf_input

    pdf_mode = not (args.cache_only or args.body_only)
    if pdf_mode:
        if args.prompt_version not in (None, pdf_input.PDF_PROMPT_VERSION):
            parser.error(f"PDF extraction requires {pdf_input.PDF_PROMPT_VERSION}")
        if not args.batch_file and not args.dry_run:
            parser.error(
                "Original PDF extraction requires an explicit Batch File job. No automatic realtime fallback."
            )
        ids = list(dict.fromkeys(args.paper))[: args.limit or None]
        papers, images, sources = pdf_input.prepare(PROJECT_ROOT, ids)
        settings = pdf_input.pdf_settings(settings)
        source.update(
            structured_context_version=pdf_input.PDF_VERSION,
            input_source="original_pdf",
            system_prompt_sha256=hashlib.sha256(load_prompt(settings.prompt_version).encode()).hexdigest(),
            pdf_sources=sources,
        )
    else:
        source["input_source"] = "historical_text"
        source.pop("structured_context_version", None)
        papers = resolve_papers(args)
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != digest:
        raise ValueError("structured input changed during loading")
    if args.dry_run:
        if pdf_mode:
            from backend.infrastructure.ingestion.llm_extraction import batch_file as bf

            print(
                "PDF pages",
                sum(x["pages"] for x in sources.values()),
                "reserve micro-CNY",
                bf.encode(pdf_input.plan(papers, images, settings))[1],
            )
        else:
            dry_run(papers, settings, modalities)
        return 0

    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{args.run_name}"
    implementation_sha256 = _implementation_fingerprint()
    if args.batch_file:
        import re

        import httpx

        from backend.infrastructure.ingestion.llm_extraction import batch_file as bf

        jobs = pdf_input.plan(papers, images, settings) if pdf_mode else bf.plan(papers, settings)
        _, reserve = bf.encode(jobs)
        print(f"Batch File: {len(jobs)} requests, reserve {reserve} micro-CNY")
        if args.batch_action == "plan":
            return 0
        if args.batch_action in ("submit", "collect"):
            base = (settings.base_url or "").rstrip("/")
            if not settings.api_key or not re.fullmatch(
                r"https://ws-[a-z0-9]+\.cn-beijing\.maas\.aliyuncs\.com/compatible-mode/v1", base
            ):
                parser.error("Expected configured Beijing workspace")
            with httpx.Client(
                base_url=base + "/",
                headers={"Authorization": "Bearer " + settings.api_key},
                timeout=90,
                trust_env=False,
            ) as session:
                job = (
                    bf.submit(session, args.batch_file, jobs, args.batch_budget_micro)
                    if args.batch_action == "submit"
                    else bf.collect(session, args.batch_file)
                )
            print(job["status"], job.get("request_counts"))
            return 0
        pending = bf.results(args.batch_file, jobs, pdf_evidence=pdf_mode)
        source.update(
            transport="batch_file",
            input_sha256=hashlib.sha256((args.batch_file / "input.jsonl").read_bytes()).hexdigest(),
            output_sha256=hashlib.sha256((args.batch_file / "output.jsonl").read_bytes()).hexdigest(),
            batch_id=json.loads((args.batch_file / "job.json").read_bytes())["id"],
            returned_models=sorted({v["model"] for v in pending.values()}),
            thinking_budget=settings.batch_thinking_budget if not settings.disable_thinking else None,
            reasoning_tokens=sum(bf.reasoning_tokens(v["usage"]) for v in pending.values()),
        )
        settings = settings.model_copy(
            update={"price_input_per_mtok": 1.0, "price_output_per_mtok": 4.0}
        )
        cache = None
        runner = bf.replay_runner(pending, settings, run_id)
    else:
        cache = None if args.no_cache else ResponseCache(PROJECT_ROOT / settings.cache_path)
        client = (
            CacheOnlyClient()
            if args.cache_only
            else ExtractionClient(
                OpenAICompatibleBackend(settings), max_retries=settings.max_retries
            )
        )
        runner = ExtractionRunner(
            client, settings, cache=cache, run_id=run_id, modalities=modalities
        )

    started = time.time()
    results = asyncio.run(runner.run(papers))
    if args.batch_file and runner.stats.failed_papers:
        raise ValueError(f"Incomplete Batch File import: {runner.stats.failed_papers}")
    if args.batch_file and pending:
        raise ValueError("unconsumed batch results")
    manifest = {
        "run_id": run_id,
        "stage": "R2-extraction",
        **source,
        "git_commit": _git_commit(),
        "implementation_sha256": implementation_sha256,
        "cache_only": args.cache_only,
        "model": settings.model,
        "base_url": settings.base_url,
        "prompt_version": settings.prompt_version,
        "runtime": {
            "request_timeout_s": settings.request_timeout_s,
            "max_output_tokens": settings.max_output_tokens,
            "batch_char_budget": settings.batch_char_budget,
            "concurrency": settings.concurrency,
            "temperature": settings.temperature,
            "disable_thinking": settings.disable_thinking,
        },
        "modalities": sorted(modalities),
        "paper_ids": [paper.paper_id for paper in papers],
        "duration_s": round(time.time() - started, 1),
        **runner.stats.as_dict(settings),
    }
    paths = write_run_outputs(PROJECT_ROOT / "outputs/runs" / run_id, results, manifest)
    if cache is not None:
        cache.close()

    stats = runner.stats
    print(
        f"run {run_id}: papers={stats.papers} calls={stats.api_calls} cache_hits={stats.cache_hits} "
        f"tokens in/out={stats.prompt_tokens}/{stats.completion_tokens} "
        f"measurements kept={stats.measurements_kept} invalid_items={stats.invalid_items}"
        + ("" if pdf_mode else f" grounding={dict(stats.grounding)} implausible={stats.implausible}")
    )
    print(f"outputs: {paths['all'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
