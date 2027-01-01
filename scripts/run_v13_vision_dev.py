"""Frozen, AI-labelled A development gallery. No HTTP, paid inference or model downloads."""

import json
import math
import os
import random
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from backend.infrastructure.eval import dev_v13 as dev

BASE = dev.ROOT / "outputs/stage5-v6/vision"
SEED = 20261224


def metrics(ranked, expected):
    rel = set(expected)
    dev.check(
        rel and rel.issubset(ranked) and len(set(ranked)) == len(ranked), "incomplete ranking"
    )
    hits = [i for i, k in enumerate(ranked, 1) if k in rel]

    def dcg(pos):
        return sum(1 / math.log2(i + 1) for i in pos if i <= 5)

    return dict(
        recall1=int(hits[0] == 1) / len(rel),
        recall5=sum(i <= 5 for i in hits) / len(rel),
        mrr=1 / hits[0],
        ndcg5=dcg(hits) / dcg(range(1, len(rel) + 1)),
    )


def bm25(captions, queries):
    def tokens(s):
        return re.findall("[a-z0-9]+", s.lower())

    docs = [Counter(tokens(c)) for c in captions]
    df = Counter(t for d in docs for t in d)
    avg = sum(d.total() for d in docs) / len(docs)

    def score(q, d):
        return sum(
            math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
            * d[t]
            * 2.5
            / (d[t] + 1.5 * (0.25 + 0.75 * d.total() / avg))
            for t in set(tokens(q))
        )

    return [[score(q, d) for d in docs] for q in queries]


def save(path, obj):
    with path.open("x") as file:
        json.dump(obj, file, indent=2, ensure_ascii=False, allow_nan=False)


def run(out):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    from backend.infrastructure.image_search.native_search import ImageEncoder

    torch.set_num_threads(2)
    a = dev.sources()
    gallery = dev.read(BASE / "gallery.json")
    qs = dev.read(BASE / "queries.json")
    notes = dict(line.split(" ", 1) for line in (BASE / "visual.txt").read_text().splitlines())
    ids = [x["id"] for x in gallery]
    dev.check(
        set(ids) == set(notes) and len(ids) == len(set(x["sha256"] for x in gallery)) == len(notes),
        "gallery",
    )
    for x in gallery:
        img = dev.ROOT / x["path"]
        folder = Path(a[x["paper"]]["md_path"]).parent
        source = next(folder.glob("*content_list.json"))
        dev.check(
            img.resolve().is_relative_to(folder.resolve())
            and dev.sha(img) == x["sha256"]
            and dev.sha(source) == x["source_sha256"]
            and any(
                r.get("type") == "image"
                and folder / r["img_path"] == img
                and r["page_idx"] + 1 == x["page"]
                and " ".join(r["image_caption"]) == x["caption"]
                for r in dev.read(source)
            ),
            x["id"],
        )
    clip = (
        Path.home()
        / ".cache/huggingface/hub/models--OFA-Sys--chinese-clip-vit-base-patch16/snapshots/36e679e65c2a2fead755ae21162091293ad37834"
    )
    bge = Path(dev.read(dev.PROFILE)["embedding_model_dir"]).expanduser()
    files = [
        BASE / k
        for k in ("gallery.json", "queries.json", "visual.txt", "contact.jpg", "gallery.py")
    ] + [
        Path(__file__),
        Path(dev.__file__),
        dev.PROFILE,
        dev.P0 / "pools.csv",
        dev.ROOT / "backend/infrastructure/image_search/native_search.py",
    ]
    save(
        out / "freeze.json",
        dict(
            gallery=gallery,
            description=notes,
            questions=qs,
            seed=SEED,
            sources={str(p.relative_to(dev.ROOT)): dev.sha(p) for p in files},
            models={
                str(m): {str(p.relative_to(m)): dev.sha(p) for p in m.iterdir() if p.is_file()}
                for m in (clip, bge)
            },
            limits="Codex descriptions and relevance on same contact sheet. No independent reference. Local CPU. BGE-M3 CLS max 512. RRF k=60. Ties by id.",
        ),
    )
    queries = [q for q, _ in qs["text"]]

    def rank(matrix):
        return [
            sorted(ids, key=lambda k: (-scores[k], k))
            for scores in (dict(zip(ids, row, strict=True)) for row in matrix)
        ]

    rng = random.Random(SEED)
    cap = [x["caption"] for x in gallery]
    ranks = {"V0": [rng.sample(ids, len(ids)) for _ in queries], "V2": rank(bm25(cap, queries))}
    enc = ImageEncoder(str(clip))
    iv = np.asarray([enc.encode_image(dev.ROOT / x["path"]) for x in gallery])
    with torch.inference_mode():
        tokens = enc._processor(text=queries, padding=True, truncation=True, return_tensors="pt")
        t = enc._model.get_text_features(**tokens)
        tv = torch.nn.functional.normalize(getattr(t, "pooler_output", t), dim=-1).cpu().numpy()
    ranks["V1"] = rank(tv @ iv.T)
    ranks["image"] = [
        [k for k in r if k != q]
        for (q, _), r in zip(
            qs["image"], rank(iv[[ids.index(q) for q, _ in qs["image"]]] @ iv.T), strict=True
        )
    ]
    del enc
    tok = AutoTokenizer.from_pretrained(bge, local_files_only=True)
    model = AutoModel.from_pretrained(bge, local_files_only=True).cpu().eval()

    def embed(texts):
        batches = []
        with torch.inference_mode():
            for i in range(0, len(texts), 4):
                x = tok(
                    texts[i : i + 4],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                )
                batches.append(
                    torch.nn.functional.normalize(
                        model(**x).last_hidden_state[:, 0], dim=-1
                    ).numpy()
                )
        return np.concatenate(batches)

    tq = embed(queries)
    ranks["V3"] = rank(tq @ embed(cap).T)
    ranks["V4"] = rank(tq @ embed([notes[k] for k in ids]).T)
    for name, modes in [("V5", ["V3", "V4"]), ("V6", ["V1", "V3", "V4"])]:
        ranks[name] = rank(
            [
                [sum(1 / (61 + r.index(k)) for r in lists) for k in ids]
                for lists in zip(*(ranks[m] for m in modes), strict=True)
            ]
        )
    summary = {}
    for name, ranked in ranks.items():
        cases = qs["image" if name == "image" else "text"]
        scores = [metrics(r, rel) for r, (_, rel) in zip(ranked, cases, strict=True)]
        summary[name] = {k: sum(s[k] for s in scores) / len(scores) for k in scores[0]}
        save(out / (name + ".json"), dict(rankings=ranked, scores=scores))
    return summary


if __name__ == "__main__":
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    start = time.monotonic()
    out = dev.ROOT / "outputs/eval/v1.3/V0-V6" / datetime.now().strftime("dev-A-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    try:
        report = run(out)
        save(out / "report.json", dict(scores=report, seconds=time.monotonic() - start, fee_cny=0))
        print(report)
    except Exception as exc:
        save(out / "failed.json", dict(error=repr(exc), seconds=time.monotonic() - start))
        raise
