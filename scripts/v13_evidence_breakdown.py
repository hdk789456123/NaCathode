"""Reproduce descriptive E4–E7 diagnostics from the frozen A6 responses without inference."""

import json
import re
from collections import Counter, defaultdict

from backend.infrastructure.eval.v13_e1_diagnostics import compare
from scripts.check_v13_stage7_dev import A6, PINNED, check, d, record


def locator_tags(locator):
    # A figure mentioned in the text does not prove that a plot supplied the value.
    if re.search(r"\bFig\b", locator, re.I):
        primary = "图号或图注"
    elif re.search(r"\bTable\b", locator, re.I):
        primary = "表号"
    elif locator in ("Introduction", "Conclusion"):
        primary = "引言或结论"
    else:
        primary = "其他或未指明"
    tags = ["全部", primary]
    if re.search(r"\bpp\d+[–-]\d+", locator) or len(set(re.findall(r"\bp(\d+)", locator))) > 1:
        tags.append("跨页标记（重复统计）")
    return tags


def build():
    for path, expected in PINNED.items():
        if A6 in path.parents:
            check(d.sha(path) == expected, "A6 digest")
    paired = A6 / "sensitivity/paired.json"
    check(
        d.sha(paired) == "9d27939b361fb266e33ab2f4b0cb945c58b8153463e6ef01df8c8a28d3ba59b9",
        "paired",
    )
    refs = {r["id"]: r for r in d.rows(A6 / "reference.jsonl")}
    tags = {k: locator_tags(r["locator"]) for k, r in refs.items()}
    counts = Counter(tag for labels in tags.values() for tag in labels)
    hits, pages, fees = defaultdict(Counter), defaultdict(Counter), Counter()
    aliases = d.read(A6 / "sensitivity/sample-groups.json")
    for raw in d.rows(A6 / "batch/output.jsonl"):
        _, arm, paper = raw["custom_id"].split("-")
        body = raw["response"]["body"]
        fees[arm] += body["usage"]["prompt_tokens"] + 4 * body["usage"]["completion_tokens"]
        rows = json.loads(body["choices"][0]["message"]["content"])["measurements"]
        gold = [record(r, paper, k, True) for k, r in refs.items() if r["paper_id"] == paper]
        preds = [record(r, paper, str(i)) for i, r in enumerate(rows, 1)]
        matches = compare(
            gold,
            preds,
            paper_id=paper,
            groups=[g for g in aliases if g["paper_id"] == paper],
            ignore_extra=gold[0].conditions,
            keep_exact=True,
        )["matched"]
        for m in matches:
            key = m["reference"]
            hits[arm].update(tags[key])
            if refs[key]["evidence_page"] == rows[int(m["prediction"]) - 1]["evidence_page"]:
                pages[arm].update(tags[key])
    check((counts["全部"], hits["PDF"]["全部"], hits["MD"]["全部"]) == (138, 95, 86), "E1 parity")
    lines = [
        "# 第三章补表 · 六篇开发样本",
        "",
        "[探索主表](README.md) · [方法和限制](delivery.md)",
        "",
        "## E4 参考定位与页码",
        "",
        "按参考中的定位文字分组。命中沿用 E1 已知字段的一对一匹配，同页指命中后预测的物理页码和参考一致。多处报告同一数值时，其他页也可能有效。图号可能来自正文引用，缺少独立的像素读数及逐条引文判定，不能据此估计读图能力或原文支持率。",
        "",
        "| 参考定位 | 参考数 | PDF 命中 / 同页 | 正文命中 / 同页 |",
        "|---|---:|---:|---:|",
    ]
    for tag, n in counts.items():
        lines.append(
            f"| {tag} | {n} | {hits['PDF'][tag]} / {pages['PDF'][tag]} | {hits['MD'][tag]} / {pages['MD'][tag]} |"
        )
    pairs = d.read(paired)["pairs"]
    check(len({x["id"] for x in pairs}) == len(pairs) == 84, "paired references")
    lines += [
        "",
        "## E5 同一测量的条件",
        "",
        "138 条中 134 条至少有一项已知条件。沿用两组都能唯一对应的 84 条，另 50 条未进入共同分母。每格依次为已知字段相符数和参考未知时模型额外填值数。额外值的准确性未判定。",
        "",
        "| 字段 | 参考已知 | PDF 相符 / 额外 | 正文相符 / 额外 |",
        "|---|---:|---:|---:|",
    ]
    for field in (*d.FIELDS, "cell_type"):
        known = sum(refs[r["id"]][field] not in (None, "unknown") for r in pairs)
        cells = []
        for arm in ("PDF", "MD"):
            wrong = sum(field in r[arm]["missing"] + r[arm]["conflict"] for r in pairs)
            extra = sum(field in r[arm]["extra"] for r in pairs)
            cells.append(f"{known - wrong} / {extra}")
        lines.append(f"| {field} | {known} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "共同记录中，PDF 有 80/84 条已知条件全符，正文有 68/84 条。参考未知但模型另填至少一项的分别为 45、51 条。全分母已知字段命中分别为 95/138、86/138。",
        "",
        "## E6 历史成本与 E7 全库覆盖",
        "",
        f"六篇共 61 页，历史 Batch 回执按每百万输入 ¥1、输出 ¥4 折算。PDF ¥{fees['PDF'] / 1e6:.6f}，正文 ¥{fees['MD'] / 1e6:.6f}。这笔费用计在第②步。缺少等量在线账单，未推算节省率。",
        "",
        "全库 1,934 篇中有 1,933 篇导入，1 篇排除。首轮汇总含 1,879 篇非空、54 篇空数组，原有 30,547 条。后续 11 篇另补 305 条，建图共 30,852 条。非空率不能代表完整召回率。",
        "",
        "在含开发回执的本机执行 python -m scripts.v13_evidence_breakdown 可重新生成本表。全库计数沿用八步计划的批次记录。",
        "",
    ]
    (d.ROOT / "docs/v13-results/extraction.md").write_text("\n".join(lines))


if __name__ == "__main__":
    build()
