"""Inspect one bound A panel, or explicitly select local OCR or configured VLM inference."""

import argparse
import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.infrastructure.ingestion.structured_visual_review import (
    describe_selected,
    local_table_ocr,
    recover_image_table,
)
from backend.infrastructure.retrieval.bound_hybrid_index import validate_corpus
from scripts.structured_a_index import FREEZE


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("panel_id")
    p.add_argument("out", type=Path)
    p.add_argument(
        "--action",
        choices=["inspect", "ocr", "vlm"],
        default="inspect",
        help="vlm sends one selected image to the configured model and may incur charges",
    )
    return p


def validate_choice(panel, action):
    if action != "inspect" and panel["action"] != action + "_review":
        raise ValueError("panel not eligible for requested action")


def main():
    args = parser().parse_args()
    manifest, _ = validate_corpus(args.corpus)
    freeze = next((Path(k) for k, v in manifest["inputs_sha256"].items() if v == FREEZE), None)
    if (
        not freeze
        or manifest.get("transform") != "structured_v1"
        or set(manifest["papers"]) != set(json.loads(freeze.read_bytes())["papers"])
    ):
        raise ValueError("expected the frozen A paper set")
    uri = (args.corpus / "parents.sqlite3").resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        row = db.execute(
            "SELECT paper,payload FROM panels WHERE json_extract(payload,'$.panel_id')=?",
            (args.panel_id,),
        ).fetchone()
    if not row or row[0] not in manifest["papers"]:
        raise ValueError("unknown panel")
    panel = json.loads(row[1])
    validate_choice(panel, args.action)
    result = panel
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.action == "ocr":
        result = recover_image_table(panel, local_table_ocr)
    elif args.action == "vlm":
        from backend.config.settings import AppSettings
        from backend.infrastructure.ingestion.llm_extraction.client import OpenAICompatibleBackend
        from scripts.extract_figures import vision_settings

        settings = vision_settings()
        model = AppSettings().resolve_vision_primary_model()
        if not model or not settings.base_url:
            raise ValueError("configure the vision model and endpoint first")
        settings = settings.model_copy(update={"model": model})
        backend = OpenAICompatibleBackend(settings, usage_component="structured_panel")
        result = asyncio.run(describe_selected(panel, backend=backend, model=model))
    with args.out.open("x") as output:
        output.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
