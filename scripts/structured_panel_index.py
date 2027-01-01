"""Create a separate, non-numeric panel corpus from previously reviewed A images."""

import argparse
import json
import shutil
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.infrastructure.ingestion.retrieval_corpus import canonical, file_sha, value_sha
from backend.infrastructure.ingestion.structured_corpus import _content_hash
from backend.infrastructure.retrieval.bound_hybrid_index import iter_rows, validate_corpus
from scripts.check_structured_a import guard
from scripts.structured_a_index import FREEZE


def panel_document(panel, note, original, length):
    m = original["metadata"]
    if (
        m["figure_group_id"] != panel["group_id"]
        or m["paper_id"] != panel["paper_id"]
        or panel["action"] != "vlm_review"
        or note["panel_id"] != panel["panel_id"]
        or panel["image_sha256"] != note["image_sha256"]
        or file_sha(Path(panel["image_path"])) != panel["image_sha256"]
        or note["numeric_use_allowed"] is not False
        or note["measurement_eligible"] is not False
        or not note["description"].strip()
    ):
        raise ValueError("unbound or ineligible panel description")
    desc = note["description"].strip()
    text = "Qualitative panel only: " + desc + "\n" + original["page_content"]
    if length(text) > 512:
        raise ValueError("panel description exceeds complete embedding budget")
    metadata = dict(
        m,
        panel_id=panel["panel_id"],
        panel_label=note.get("panel_label"),
        image_path=panel["image_path"],
        image_paths=[panel["image_path"]],
        image_sha256=panel["image_sha256"],
        visual_description=desc,
        visual_inference=True,
        visual_source=note["source"],
        numeric_use_allowed=False,
        measurement_eligible=False,
        chunk_text_sha256=_content_hash(text),
        chunk_id="panel:" + value_sha([m["chunk_id"], note]),
    )
    return dict(page_content=text, metadata=metadata)


def build_panel_snapshot(source, notes, dest, *, include_originals=False):
    from transformers import AutoTokenizer

    manifest, path = validate_corpus(source)
    inputs = manifest["inputs_sha256"].copy()
    freeze = next(Path(k) for k, v in inputs.items() if v == FREEZE)
    if manifest["transform"] != "structured_v1" or set(manifest["papers"]) != set(
        json.loads(freeze.read_bytes())["papers"]
    ):
        raise ValueError("only structured A snapshots are allowed")
    tokenizer = next(Path(k) for k in inputs if Path(k).name == "tokenizer.json")
    tok = AutoTokenizer.from_pretrained(str(tokenizer.parent), local_files_only=True)
    parents = source / "parents.sqlite3"
    groups = {}
    for row in iter_rows(path):
        if row["metadata"]["modality"] == "figure_caption":
            groups.setdefault(row["metadata"]["figure_group_id"], []).append(row)
    with closing(
        sqlite3.connect(parents.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        panels = {
            p["panel_id"]: p
            for p in (json.loads(r[0]) for r in db.execute("select payload from panels"))
        }
    inputs[str(notes.resolve())] = file_sha(notes)
    inputs[str((source / "manifest.json").resolve())] = file_sha(source / "manifest.json")
    selected = list(map(json.loads, notes.read_bytes().splitlines()))
    if not selected or len({n["panel_id"] for n in selected}) != len(selected):
        raise ValueError("empty or duplicate panel list")
    dest.mkdir(exist_ok=False)
    shutil.copyfile(parents, dest / "parents.sqlite3")
    counts = Counter()
    with (dest / "chunk_preview.jsonl").open("x") as f:
        if include_originals:
            for original in iter_rows(path):
                f.write(canonical(original) + "\n")
                counts[original["metadata"]["paper_id"]] += 1
        for note in selected:
            panel = panels[note["panel_id"]]
            for original in groups[panel["group_id"]]:
                row = panel_document(
                    panel, note, original, lambda s: len(tok.encode(s, truncation=False))
                )
                f.write(canonical(row) + "\n")
                counts[panel["paper_id"]] += 1
    data = dict(
        schema=manifest["schema"],
        transform="structured_v1",
        purpose="combined" if include_originals else "qualitative_panel_only",
        indexed_papers=len(counts),
        papers=counts,
        chunks=sum(counts.values()),
        inputs_sha256=inputs,
        quality_certified=False,
        api_calls=0,
        implementation_sha256=file_sha(Path(__file__)),
        artifacts_sha256={p.name: file_sha(p) for p in dest.iterdir()},
    )
    (dest / "manifest.json").write_text(canonical(data) + "\n")
    validate_corpus(dest)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "notes", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--include-originals", action="store_true")
    args = parser.parse_args()
    sys.addaudithook(guard)
    print(
        build_panel_snapshot(
            args.source, args.notes, args.dest, include_originals=args.include_originals
        )
    )
