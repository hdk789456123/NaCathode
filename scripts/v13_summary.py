"""Share aggregate statistics and figures without exposing questions or full responses."""

import json
import sys
from pathlib import Path

from scripts.v13_explore_inputs import OUT, ROOT, check, d, read
from scripts.v13_explore_report import costs


def rate_interval(count, n):
    """Wilson score interval, descriptive only, one source per numeric item."""
    if not 0 <= count <= n or not n:
        raise ValueError("invalid denominator")
    z = 1.959963984540054
    p = count / n
    center = (count + z**2 / 2) / (n + z**2)
    half = z * (count * (1 - p) + z**2 / 4) ** 0.5 / (n + z**2)
    return f"{p:.1%} [{max(0, center - half):.1%}, {min(1, center + half):.1%}]"


def confidence_rows(groups, rows):
    for arm, group in groups.items():
        subset = [v for v in rows if v["arm"] == arm]
        check(len(subset) == group["n"] == 88, "confidence denominator")
        for grade in ("high", "medium", "low", "unknown"):
            items = [v for v in subset if v["confidence"] == grade]
            n = len(items)
            if not n:
                continue
            correct = sum(v["score"] == 1 for v in items)
            wrong = sum(v["answered"] and v["score"] == 0 for v in items)
            absent = sum(not v["answered"] for v in items)
            check(correct + wrong + absent == n, "numeric outcomes")
            yield [
                arm,
                grade,
                n,
                rate_interval(n, len(subset)),
                rate_interval(correct, n),
                rate_interval(sum(v["supported"] for v in items), n),
                rate_interval(wrong, n),
                absent,
            ]
        check(all(v["confidence"] in ("high", "medium", "low", "unknown") for v in subset), "grade")


def build(path):
    results = read(path / "report.json")
    rows = read(path / "scores.json")
    check(
        results["cost"] == costs() and d.sha(OUT / "paid.jsonl") == results["hashes"]["paid.jsonl"],
        "ledger",
    )
    check(len(rows) == 451, "roster")
    controls = read(OUT / "local-controls.json")
    arms = read(OUT / "extraction.json")
    simple = read(OUT / "simple/report.json")
    groups = {**simple, **results["groups"]}
    flow = read(path / "flow.json")
    runs = read(OUT / "agent/report.json")
    agent = {
        name: {
            k: sum(r[k] for r in runs if r["off"] == name)
            for k in ("refined", "revised", "judged", "supported")
        }
        for name in ("none", "crag_enabled", "self_rag_enabled", "llm_judge_enabled")
    }
    rows += read(OUT / "simple/scores.json")
    out = ROOT / "docs/v13-results"
    out.mkdir(exist_ok=True)
    lines = [
        "# NaCathode 探索性实验主表",
        "",
        "[方法、限制和演示](delivery.md) · [机器可读聚合表](aggregate.json)",
        "",
        "本轮采用 AI 辅助参考和评阅。B、C 已有探索性暴露，缺少独立人工标注与盲审。差值按前者减后者计算。",
        "",
    ]

    def table(title, head, records):
        lines.extend(
            [
                "## " + title,
                "",
                "| " + " | ".join(head.split()) + " |",
                "|" + "---|" * len(head.split()),
            ]
        )
        for row in records:
            lines.append("| " + " | ".join(map(str, row)) + " |")
        lines.append("")

    comparisons = []
    for label, x in zip(
        ["E1-PDF − MD", "G3 − G2", "Q6 − Q4", "Q5 − Q4", "Q6 − Q5", "Q6 − Q2"],
        [results["E"], results["G"], *results["pairs"]],
        strict=True,
    ):
        if x.get("difference") is None:
            comparisons.append([label, "待判", "未定义", "未定义", "未定义"])
            continue
        p = x.get("paired")
        comparisons.append(
            [
                label,
                x["clusters"],
                f"{100 * x['difference']:+.2f}",
                " 至 ".join(f"{100 * z:+.2f}" for z in x["ci95"]),
                f"{p['first_higher']} / {p['second_higher']} / {p['tied']}" if p else "—",
            ]
        )
    table(
        "三章主比较与问答消融", "比较 来源数 差值（百分点） 95%区间（百分点） 胜/负/平", comparisons
    )
    lines.extend(
        [
            "前三项为主比较。按论文配对重采样 10,000 次，种子 20261224。交换检验的 Holm 校正结果仅供探索，"
            + "，".join(
                f"{k} {v:.4f}" if v is not None else f"{k} 未定义"
                for k, v in results["holm"].items()
            )
            + "。",
            "",
        ]
    )
    table(
        "第三章　科学信息抽取",
        "方法 命中 预测 已知字段F1",
        [
            [
                a,
                x["hits"],
                x.get("predictions", x.get("measurement_candidates")),
                f"{x['micro_f1']:.2%}",
            ]
            for a, x in [("E1-Reg", controls["E1_Reg"]), *arms.items()]
        ],
    )
    lines.extend(
        [
            "六篇共 138 条 AI 参考，沿用开发阶段看过预测后整理的样品别名。正则组的缺样品记录和关思考组的一条空数值均在分母内。PDF 与正文差值区间跨零。",
            "",
            "[抽取补表](extraction.md)列出页码、条件、历史估价及全库覆盖。",
            "",
            "## 第四章　知识图谱与材料",
            "",
            "新版图谱覆盖 1,933 篇，另有 1 篇排除。B 池 100 篇中 95 篇有 AI 参考，固定同篇测量归属后 G2、G3 均为 1,263/1,698。1,557 条图测量含后补记录。B 池没有触发任何条件恢复，无法评估恢复收益。预测、SHAP 与多模态的开发结果沿用第⑤步。",
            "",
        ]
    )
    table(
        "第五章　定量问答",
        "组别 数值且单位正确 目标正确 待判 引文支持 同时正确 投影",
        [
            [
                a,
                x["hit"],
                f"{x['correct']}/88",
                x["unknown"],
                x["supported"],
                x["joint"],
                x["bound"],
            ]
            for a, x in groups.items()
        ],
    )
    lines += [
        "Q0 无证据直答、Q1 BM25 原始块检索为探索基线，均采用相同的 1% 数值规则与隐藏参考 AI 评审，未纳入三项主比较。",
        "",
    ]
    for a, x in groups.items():
        check(sum(v["score"] or 0 for v in rows if v["arm"] == a) == x["correct"], "rescore")
    table(
        "条件分层",
        "组别 类型 题数 正确 待判",
        [
            [a, k, t["n"], t["correct"], t["unknown"]]
            for a, x in groups.items()
            for k, t in x.get("kind_groups", {}).items()
        ],
    )
    table(
        "模型自报可信等级",
        "组别 等级 题数 覆盖率 正确率 引文支持率 给错数值或目标 未给数值",
        confidence_rows(groups, rows),
    )
    lines += [
        "方括号为描述性 Wilson 95% 区间。覆盖率以各组 88 题为分母，其余比例以该等级题数为分母。空等级省略，unknown 表示缺少等级。未给数值包含格式无效。模型自报的等级没有经过概率校准。",
        "",
    ]
    table(
        "错误诊断",
        "组别 证据不足 空上下文 无结果 数值或单位 目标错配 格式无效 评阅缺失",
        [
            [
                a,
                *[
                    x["errors"].get(k, 0)
                    for k in (
                        "insufficient_context",
                        "no_context",
                        "no_result",
                        "value_or_unit",
                        "target_or_condition",
                        "invalid",
                        "review_unknown",
                    )
                ],
            ]
            for a, x in groups.items()
        ],
    )
    table(
        "指定论文检索",
        "组别 Recall@5 Recall@10 MRR@20 nDCG@5",
        [
            [f"R{i}", *[f"{x[k]:.3f}" for k in ("recall5", "recall10", "mrr20", "ndcg5")]]
            for i, x in enumerate(results["ranking"])
        ],
    )
    table(
        "A 池分块对照",
        "组别 块数 论文前五 任一锚点行 全部锚点行",
        [
            [a, x["chunks"], x["paper5"], x["any_line"], x["all_lines"]]
            for a, x in controls["chunk"].items()
        ],
    )
    probes = read(OUT / "query-probe.json") if (OUT / "query-probe.json").exists() else []
    if probes:
        lines += [
            "另设 6 个 A 池场景。U0 原问、U1 改写、U2 拆问、U3 假设文段、U4 上位问题、U5 合并的前五篇覆盖题数依次为 "
            + "、".join(str(sum(r["arms"][i]["found"] for r in probes)) for i in range(6))
            + "。",
            "",
        ]
    table(
        "给定原文片段的阅读诊断",
        "类型 题数 通过 待判 指明限制 无依据数值",
        [
            [a, x["n"], x["correct"], x["unknown"], x["limitation"], x["unsupported_number"]]
            for a, x in results["passage"].items()
        ],
    )
    table(
        "四题核验组件回放",
        "关闭项 二次获取 修订 调用裁判 判为支持",
        [[name, *x.values()] for name, x in agent.items()],
    )
    lines += [
        "四题使用同一批 A 池草稿，二次获取复用首轮上下文。支持判定变化不能当作正确率变化。",
        "",
    ]
    c = results["cost"]
    table(
        "本批费用与请求延迟",
        "用途 请求 输入token 输出token 估价（元） P50/P95（秒）",
        [
            [
                k,
                t["count"],
                t["input"],
                t["output"],
                f"{t['micro'] / 1e6:.6f}",
                " / ".join(f"{z:.2f}" for z in t["seconds_p50_p95"]),
            ]
            for k, t in c["groups"].items()
        ],
    )
    lines.extend(
        [
            f"共 {c['requests']} 次百炼请求，回执估价 ¥{c['micro'] / 1e6:.6f}，上限 ¥80。历史批次另计，以平台账单为准。非流式调用没有首字延迟。",
            "",
            "![回答与引文](qa.svg)",
            "",
            "在项目根目录通过 sib-rag-py311 离线复算。需要保留在本机的首次回执和数据快照。",
            "",
            "    python -m scripts.v13_explore_extraction",
            "    python -m scripts.v13_evidence_breakdown",
            "    python -m scripts.v13_graph_pairs",
            "    python -m scripts.v13_simple_qa --score",
            "    python -m scripts.v13_explore_report",
            f"    python -m scripts.v13_trace {path.relative_to(ROOT)}",
            f"    python -m scripts.v13_summary {path.relative_to(ROOT)}",
            "",
        ]
    )
    (out / "README.md").write_text("\n".join(lines))
    (out / "aggregate.json").write_text(
        json.dumps(
            dict(
                results=results,
                controls=controls,
                extraction=arms,
                simple=simple,
                agent=agent,
                flow=flow,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"svg.hashsalt": "v13", "svg.fonttype": "none"})
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for offset, k, label, color in [
        (-0.18, "correct", "Target aligned", "#19716e"),
        (0.18, "joint", "Aligned and citation supported", "#365087"),
    ]:
        bars = ax.barh(
            [i + offset for i in range(len(groups))],
            [groups[a][k] for a in groups],
            height=0.32,
            label=label,
            color=color,
        )
        ax.bar_label(bars, padding=4)
    ax.set_yticks(range(len(groups)), list(groups))
    ax.set_xlim(0, 94)
    ax.set_xlabel("Questions out of 88 (AI-assisted exploration)")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
    fig.savefig(out / "qa.svg", metadata={"Date": None})
    plt.close(fig)
    svg = out / "qa.svg"
    svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
