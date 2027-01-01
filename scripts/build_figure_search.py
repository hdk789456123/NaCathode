"""Index captioned MinerU illustrations locally, preserving paper and page identity."""

from __future__ import annotations

import json
import os
from pathlib import Path

from PIL import Image

from backend.infrastructure.image_search.native_search import (
    ImageEncoder,
    _normalize_feature_vector,
)

ROOT = Path("data/processed")
MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"


def figures(root: Path):

    for line in (root / "corpus_registry.jsonl").read_text().splitlines():
        paper = json.loads(line)
        pid = paper["paper_id"]
        if paper.get("duplicate_of") or paper["screen_label"] not in {
            "cathode_research",
            "review",
            "cathode_computational",
        }:
            continue
        folder = Path(paper["md_path"]).resolve().parent.relative_to(Path.cwd())
        lists = sorted(folder.glob("*_content_list.json"))
        if len({p.read_bytes() for p in lists}) != 1:
            raise ValueError(f"ambiguous content list {pid}")
        content = lists[0]
        for i, item in enumerate(json.loads(content.read_text())):
            if item.get("type") != "image" or not item.get("img_path"):
                continue
            path = folder / item["img_path"]
            caption = " ".join(item.get("image_caption") or []).strip()
            if (
                not caption
                or not path.is_file()
                or not path.resolve().is_relative_to(folder.resolve())
            ):
                continue
            yield dict(
                figure_id=f"{pid}-{i}",
                image_path=str(path),
                source=pid,
                source_name=paper["title"],
                caption=caption,
                model=MODEL,
                section_label=f"{pid} · p.{item['page_idx'] + 1}",
            )


def main():
    import torch

    torch.set_num_threads(4)
    encoder = ImageEncoder(MODEL)
    encoder._lazy_init()
    out = ROOT / "image_index.jsonl"
    if out.exists():
        raise FileExistsError(out)
    pending = out.with_suffix(".partial")
    items = list(figures(ROOT))
    print("captioned figures", len(items), flush=True)
    if not items:
        raise ValueError("No captioned images")
    with pending.open("x") as stream:
        for start in range(0, len(items), 16):
            batch = items[start : start + 16]
            images = []
            for row in batch:
                with Image.open(row["image_path"]) as img:
                    images.append(img.convert("RGB"))
            with torch.inference_mode():
                result = encoder._model.get_image_features(
                    **encoder._processor(images=images, return_tensors="pt")
                )
                features = getattr(result, "pooler_output", result).cpu().numpy()
            for row, vec in zip(batch, features, strict=True):
                row["embedding"] = _normalize_feature_vector(vec)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if start % 320 == 0:
                print(start + len(batch), flush=True)
    os.link(pending, out)
    pending.unlink()
    print("published", len(items), flush=True)


if __name__ == "__main__":
    main()
