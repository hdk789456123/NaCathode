"""Separate source-only navigation from optional second-pass location hints."""

import csv
import json
import os
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from scripts.prepare_stage3_blind_locations import BASE, BLIND, sha


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def verify_pages(roster, pages, mentions):
    expected = {(pid, i) for pid, count in roster.items() for i in range(1, count + 1)}
    listed = {(r["paper_id"], r["physical_page"]): r["candidates"] for r in pages}
    counts = Counter((r["paper_id"], r["page"]) for r in mentions)
    if set(listed) != expected or len(listed) != len(pages):
        raise ValueError("missing, duplicate or unknown pages")
    if len({r["id"] for r in mentions}) != len(mentions):
        raise ValueError("duplicate location ID")
    if counts.keys() - expected or any(counts[k] != v for k, v in listed.items()):
        raise ValueError("location page mismatch")


def page_link(path, folder, page):
    href = quote(os.path.relpath(path, folder), safe="/") + f"#page={page}"
    return f'<a target="_blank" rel="noopener" href="{href}">{page}</a>'


def document(title, note, body):
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>body{{max-width:1000px;margin:2em auto;padding:0 1em;font:16px/1.65 system-ui;color:#18344b}}a{{display:inline-block;text-align:center;margin:3px;padding:3px 8px;background:#edf5fa;color:#125e85;border-radius:4px}}a:visited{{color:#754087}}section,details{{border-top:1px solid #ddd;padding:9px 0}}b{{margin-right:12px}}summary{{cursor:pointer}}li{{margin-bottom:1em;overflow-wrap:anywhere}}small{{color:#535e69}}</style>
<h1>{title}</h1><p>{note}</p>{body}</html>"""


def build(dest):
    hints = BASE / "blind-locations"
    seal = json.loads((BLIND / "preflight.json").read_bytes())
    meta = json.loads((hints / "summary.json").read_bytes())
    if seal["roster_binding"] != meta["source_binding"]:
        raise ValueError("different source rosters")
    for directory, files in [(BLIND, seal["inputs"]), (hints, meta["outputs"])]:
        for name, h in files.items():
            if sha(directory / name) != h:
                raise ValueError(f"source changed: {name}")
    with (BLIND / "papers.csv").open(encoding="utf-8-sig") as f:
        roster = {r["paper_id"]: int(r["page_count"]) for r in csv.DictReader(f)}
    sources = json.loads((BLIND / "sources.json").read_bytes())
    paths = {s["paper_id"]: Path(s["pdf_path"]) for s in sources}
    if (
        len(paths) != len(sources)
        or paths.keys() != roster.keys()
        or len(paths) != seal["registered"]
    ):
        raise ValueError("source mismatch")
    pages = read_jsonl(hints / "pages.jsonl")
    mentions = read_jsonl(hints / "candidates.jsonl")
    verify_pages(roster, pages, mentions)
    by_page = defaultdict(list)
    for r in mentions:
        by_page[r["paper_id"], r["page"]].append(r)
    repeats = Counter(
        (r["paper_id"], r["property"], r["value"]) for r in mentions if r["value"] is not None
    )
    dest.mkdir(mode=0o700, exist_ok=False)
    first = dest / "source-only"
    second = dest / "second-pass"
    first.mkdir(mode=0o700)
    second.mkdir(mode=0o700)
    primary = []
    extra = []
    with (first / "review.csv").open("x", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["paper_id", "physical_page", "reviewer", "completed_utc", "review_status", "notes"]
        )
        for pid, n in roster.items():
            links = []
            for page in range(1, n + 1):
                out.writerow([pid, page, "", "", "", ""])
                links.append(page_link(paths[pid], first, page))
            primary.append(f"<section><b>{escape(pid)}</b>{''.join(links)}</section>")
    (first / "index.html").write_text(
        document(
            "原文逐页盲标",
            "按 PDF 物理页逐页查看，在独立副本上登记进度。页码链接在浏览器中打开原文，若阅读器未跳转请手动定位。",
            "".join(primary),
        )
    )
    for r in pages:
        pid, i = r["paper_id"], r["physical_page"]
        hits = by_page[pid, i]
        flags = " · ".join(
            {
                "short_text": "文字稀少，查看原图",
                "no_candidate": "需通读",
                "figure_or_table": "图表提示",
            }[x]
            for x in r["flags"]
        )
        parts = []
        for h in hits:
            rep = repeats[pid, h["property"], h["value"]]
            info = f"同篇同指标数值出现 {rep} 次，核对样品与条件" if rep > 1 else ""
            warning = " · ".join([info, *h["flags"]]).strip(" ·")
            parts.append(
                f"<li><b>{escape(h['raw'])}</b>{escape(h['property'])} <small>{escape(warning)}</small><br>{escape(h['passage'])}</li>"
            )
        extra.append(
            f"<details><summary>{escape(pid)} 第 {i} 页 · {len(hits)} 处　{flags}</summary>原文第 {page_link(paths[pid], second, i)} 页<ol>{''.join(parts)}</ol></details>"
        )
    (second / "index.html").write_text(
        document(
            "原文查漏 · 仅限独立首标完成后",
            "仅供复查。相同数值可能对应不同样品或条件，不能自动合并。零提示页面仍须核对图内文字、表头和并列数值。",
            "".join(extra),
        )
    )
    summary = dict(
        papers=len(roster),
        pages=len(pages),
        mentions=len(mentions),
        repeated_groups=sum(c > 1 for c in repeats.values()),
        binding=meta["source_binding"],
        files={str(p.relative_to(dest)): sha(p) for p in dest.glob("*/*")},
    )
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    build(BASE / "page-review")
