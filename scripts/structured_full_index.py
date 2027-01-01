"""Build the structured corpus from the registry and local BGE-M3 model."""

import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

from backend.infrastructure.ingestion.structured_corpus import Budget, build_snapshot, file_sha
from backend.infrastructure.retrieval.bound_hybrid_index import model_files
from backend.infrastructure.retrieval.profile import RetrievalProfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/indices/structured-rc3"


def resolve_build_model(root: Path, profile_path: Path) -> Path:
    """Bootstrap without opening a previous index or its encoding contract."""
    profile = RetrievalProfile.model_validate_json((root / profile_path).read_bytes())
    if profile.embedding_model_dir is None:
        raise ValueError("Set embedding_model_dir before building the corpus")
    model = (root / profile.embedding_model_dir.expanduser()).resolve()
    if not (model / "tokenizer.json").is_file():
        raise FileNotFoundError(model / "tokenizer.json")
    model_files(model)
    return model


def main():
    os.chdir(ROOT)
    os.environ["HF_HUB_OFFLINE"] = "1"
    model = resolve_build_model(ROOT, Path("config/retrieval-full.json"))
    registry = ROOT / "data/processed/corpus_registry.jsonl"
    reviews = OUT / "inputs/reviews.json"
    notes = json.loads(reviews.read_bytes())
    records = [
        r
        for r in map(json.loads, registry.read_bytes().splitlines())
        if not r.get("duplicate_of")
        and r["screen_label"] in {"review", "cathode_research", "cathode_computational"}
    ]
    if len(records) != 2136 or len({r["sha256"] for r in records}) != len(records):
        raise ValueError("unexpected registry selection")
    OUT.mkdir(parents=True, exist_ok=True)
    failures = {}
    missing = []
    stats = Counter()
    for i, r in enumerate(records, 1):
        r.update(reviews=notes, allow_missing_images=True, allow_table_review=True)
        md = Path(r["md_path"])
        try:
            pdf = next(p for p in map(Path, r["paths"]) if p.is_file())
            if file_sha(pdf) != r["sha256"] or r["parse_status"] != "done" or not md.stat().st_size:
                raise ValueError("source mismatch")
            lists = sorted(md.parent.glob("*_content_list.json"))
            if len({file_sha(f) for f in lists}) != 1:
                raise ValueError("content list missing or ambiguous")
            items = json.loads(lists[0].read_bytes())
            if not items:
                raise ValueError("empty list")
            for item in items:
                stats[item["type"]] += 1
                if item["type"] in {"image", "chart", "table"} and item.get("img_path"):
                    path = (md.parent / item["img_path"]).resolve()
                    if not path.is_relative_to(md.parent.resolve()):
                        raise ValueError("external path")
                    if not path.is_file():
                        missing.append([r["paper_id"], item["type"], str(path)])
            stats[r["screen_label"]] += 1
        except (OSError, ValueError, StopIteration, KeyError) as exc:
            failures[r["paper_id"]] = repr(exc)
        if i % 100 == 0:
            print("checked", i, "failures", len(failures), flush=True)
    result = dict(
        papers=len(records),
        counts=stats,
        missing_images=missing,
        failures=failures,
        model=str(model),
    )
    (OUT / "preflight.json").write_text(json.dumps(result, indent=2))
    if failures:
        raise ValueError("review preflight.json")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)

    @lru_cache(maxsize=8192)
    def size(text):
        return len(tok.encode(text, truncation=False))

    bindings = {str(p): file_sha(p) for p in (registry, reviews, model / "tokenizer.json")}
    summary = build_snapshot(records, OUT / "corpus", Budget(size), bindings=bindings)
    print(summary["chunks_by_modality"], summary["stats"], flush=True)


if __name__ == "__main__":
    main()
