from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.infrastructure.ingestion.structured_corpus import SCHEMA  # noqa: E402


def main(argv=None):
    """Build one isolated snapshot. Do not switch the serving profile here."""
    import json
    import subprocess

    from scripts.structured_full_index import OUT
    from scripts.structured_full_index import main as build_corpus

    parser = argparse.ArgumentParser(description="Build the sodium battery RAG index from structured MinerU outputs.")
    parser.add_argument("--resume", action="store_true", help="Resume a complete corpus and bound shards")
    args = parser.parse_args(argv)
    corpus = OUT / "corpus"
    encoding = OUT / "encoding"
    index = OUT / "index"
    if not args.resume:
        if any(p.exists() for p in (corpus, encoding, index)):
            parser.error("Existing snapshot detected. Use --resume after checking active writers.")
        build_corpus()
    source = json.loads((corpus / "manifest.json").read_bytes())
    if source.get("schema") != SCHEMA or source.get("transform") != "structured_v1" or source.get("indexed_papers") != 2136:
        parser.error("Expected the complete structured corpus")
    model = json.loads((OUT / "preflight.json").read_bytes())["model"]

    def run(module, *options):
        subprocess.run([sys.executable, "-m", "scripts." + module, *options],
                       cwd=PROJECT_ROOT, check=True)

    run("build_bound_hybrid_index", "--corpus", corpus, "--local-model-dir", model,
        "--out-dir", encoding, "--max-length", "512", *(["--resume"] if encoding.exists() else []))
    run("materialize_bound_hybrid_index", "--encoding-dir", encoding, "--out-dir", index,
        "--collection-name", "structured_rc3", *(["--resume"] if index.exists() else []))
    run("smoke_bound_hybrid_index", "--index-dir", index, "--out-dir", OUT / "smoke")


if __name__ == "__main__":
    main()
