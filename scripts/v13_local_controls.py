"""A pool only. Equal-budget local BM25 passage controls and regex measurement reference."""

import json
import re
import sqlite3
import tempfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.domain.query_understanding import query_plan
from backend.infrastructure.eval.regex_ablation import CANONICAL_UNITS, extract_candidates
from backend.infrastructure.ingestion.structured_corpus import normalize
from backend.infrastructure.retrieval.text_index import _BM25Index
from scripts.check_v13_stage7_dev import A6, known_fields_score, record
from scripts.v13_explore_inputs import OUT, REFERENCE, ROOT, check, d, read, save


def regex_control(available):
    refs = defaultdict(list)
    aliases = defaultdict(list)
    for r in d.rows(A6 / "reference.jsonl"):
        p = r["paper_id"]
        refs[p].append(record(r, p, r["id"], True))
    for r in read(A6 / "sensitivity/sample-groups.json"):
        aliases[r["paper_id"]].append(r)
    with tempfile.TemporaryDirectory() as t:
        with (Path(t) / "chunk_preview.jsonl").open("w") as file:
            for p in refs:
                for x in available[p]:
                    file.write(json.dumps(x, ensure_ascii=False) + "\n")
        candidates, _, stats, papers = extract_candidates(Path(t))
    check(papers <= set(refs), "regex scope")
    preds = defaultdict(list)
    for i, r in enumerate(candidates):
        p = r["paper_id"]
        if r.get("material_mention"):
            r["unit"] = CANONICAL_UNITS[r["property"]]
            r.setdefault("cell_type", "unknown")
            preds[p].append(record(r, p, str(i), True))
    h = sum(
        known_fields_score(refs[p], preds[p], paper_id=p, groups=aliases[p])["hits"] for p in refs
    )
    return dict(
        stats,
        hits=h,
        missing_sample=len(candidates) - sum(map(len, preds.values())),
        references=138,
        micro_f1=2 * h / (138 + len(candidates)),
    )


def normalize_match(s):
    return re.sub(r"[^a-z0-9]", "", normalize(s).lower())


def context(hits):
    budget = 8000
    parts = []
    seen = set()
    for h in hits:
        text = h.metadata["parent"] or h.page_content
        if text in seen:
            continue
        seen.add(text)
        parts.append(text[:budget])
        budget -= len(parts[-1])
        if not budget:
            break
    return parts


def run():
    root = ROOT / read(d.PROFILE)["index"]
    refs = read(REFERENCE / "anchors.json")
    questions = read(REFERENCE / "questions.json")
    check(len(refs) == 39 and set(questions) == set(refs), "A")
    papers = {x["paper"] for x in refs.values()}
    allowed = d.sources()
    check(papers <= set(allowed), "A sources")
    files = {
        r["paper_id"]: Path(r["md_path"]) for r in d.rows(d.REGISTRY) if r["paper_id"] in allowed
    }
    targets = {}
    rows = defaultdict(list)
    for r in d.rows(root.parent / "corpus/chunk_preview.jsonl"):
        p = r["metadata"]["paper_id"]
        if p in allowed:
            rows[p].append(r)
    reg = regex_control(rows)
    variants = defaultdict(list)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)

    def add(group, p, text, parent=""):
        if text.strip():
            variants[group].append(
                Document(
                    page_content=normalize(text),
                    metadata=dict(
                        paper=p, chunk_id=f"{group}-{len(variants[group])}", parent=parent
                    ),
                )
            )

    with closing(
        sqlite3.connect(
            (root.parent / "corpus/parents.sqlite3").as_uri() + "?mode=ro&immutable=1", uri=True
        )
    ) as db:
        for k, r in refs.items():
            p = r["paper"]
            check(d.sha(files[p]) == r["md_sha256"], "source")
            raw = files[p].read_text()
            targets[k] = [normalize_match(raw.splitlines()[n - 1]) for n in r["lines"]]
            check(all(targets[k]), "empty anchor")
            for i in range(0, len(raw), 1050):
                add("C0", p, raw[i : i + 1200])
            for text in splitter.split_text(raw):
                add("C1", p, text)
            for a in rows[p]:
                m = a["metadata"]
                parent = db.execute(
                    "select raw from parents where id=? and paper=?", (m["parent_id"], p)
                ).fetchone()
                body = parent[0] if parent else ""
                if m["modality"] == "text":
                    add("C2", p, a["page_content"])
                    add("C3", p, a["page_content"], body)
                add("C4", p, a["page_content"], body)
    check(len(variants) == 5, "variants")
    results = {}
    for group, docs in sorted(variants.items()):
        idx = _BM25Index(docs, k1=1.5, b=0.75)
        entries = []
        for k, q in questions.items():
            hits = idx.search(q, top_k=10)
            p = refs[k]["paper"]
            fragments = context(hits)
            anchors = targets[k]
            matched = [any(a in normalize_match(s) for s in fragments) for a in anchors]
            entries.append(
                dict(
                    paper5=any(h.metadata["paper"] == p for h in hits[:5]),
                    any_line=any(matched),
                    all_lines=all(matched),
                    chars=sum(map(len, fragments)),
                )
            )
        results[group] = dict(
            chunks=len(docs), n=len(entries), **{f: sum(x[f] for x in entries) for f in entries[0]}
        )
    plans = [query_plan(q) for q in questions.values()]
    report = dict(
        E1_Reg=reg,
        chunk=results,
        query_eligibility=dict(
            n=len(plans),
            rewrite=sum(
                p.resolved_query != q for p, q in zip(plans, questions.values(), strict=True)
            ),
            split=sum(len(p.intents) > 1 for p in plans),
            stepback=sum(bool(p.step_back_query) for p in plans),
            hyde=sum(p.allow_hyde for p in plans),
        ),
    )
    print(report)
    save(OUT / "local-controls.json", report)


if __name__ == "__main__":
    run()
