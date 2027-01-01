"""Build a fresh development snapshot from the pinned A-only paper list."""

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.infrastructure.ingestion.structured_corpus import Budget, build_snapshot, file_sha
from backend.infrastructure.retrieval.bound_hybrid_index import validate_corpus

FREEZE = "15bc76d722aa65e7df41a1cc4157ba34866f24aac567525ae0443ec2bd70dd8c"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    freeze = root / "outputs/eval/v1.1/P1/search_freeze.json"
    registry = root / "data/processed/corpus_registry.jsonl"
    if file_sha(freeze) != FREEZE:
        raise ValueError("A paper list changed")
    papers = json.loads(freeze.read_bytes())["papers"]
    if len(set(papers)) != 40 or len(papers) != 40:
        raise ValueError("expected 40 A papers")
    records = {
        r["paper_id"]: r
        for r in map(json.loads, registry.read_bytes().splitlines())
        if r["paper_id"] in papers
    }
    for r in records.values():
        r["paths"] = [str(root / p) for p in r["paths"]]
        r["md_path"] = str(root / r["md_path"])
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model.resolve()), local_files_only=True, trust_remote_code=False
    )

    @lru_cache(maxsize=8192)
    def size(s):
        return len(tokenizer.encode(s, add_special_tokens=True, truncation=False))

    bindings = {
        str(p): file_sha(p) for p in (freeze, registry, args.model.resolve() / "tokenizer.json")
    }
    if args.reviews:
        source = args.reviews.resolve()
        bindings[str(source)] = file_sha(source)
        reviews = json.loads(source.read_bytes())
        for record in records.values():
            record["reviews"] = reviews
    report = build_snapshot(
        [records[p] for p in papers], args.output, Budget(size), bindings=bindings
    )
    validate_corpus(args.output)
    print({k: v for k, v in report.items() if k not in {"inputs_sha256", "papers"}})


if __name__ == "__main__":
    main()
