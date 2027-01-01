"""Render the public NaCathode 14B curves and paired comparison from aggregates only."""

import argparse
from pathlib import Path

from scripts.sft_14b import load
from scripts.v14_figures import BLUE, GOLD, GRAY, INK, finish, pct, plt, setup

DOC = Path("docs/sft-14b")


def canvas(title, note):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.7))
    fig.subplots_adjust(left=0.10, right=0.965, top=0.72, bottom=0.18, wspace=0.39)
    fig.text(0.035, 0.91, title, fontsize=15, weight="bold")
    fig.text(0.035, 0.83, note, color=GRAY, fontsize=9)
    return fig, axes


def training(data, out):
    fig, (a, b) = canvas(
        "NaCathode   |   Qwen3-14B 的三轮 LoRA 训练",
        "左图使用对数刻度展示训练损失。右图只标出平台实际返回的验证点，较低的验证损失更好。",
    )
    rows = data["curve"]
    val = data["validation"]
    a.set_title("A   训练损失", loc="left")
    b.set_title("B   验证损失", loc="left")
    a.semilogy([r["epoch"] for r in rows], [r["loss"] for r in rows], color=BLUE, lw=1.6)
    b.plot([r["epoch"] for r in val], [r["eval_loss"] for r in val], lw=1.6, marker="o", color=GOLD)
    b.margins(y=0.3)
    for row in val:
        b.annotate(
            f"{row['eval_loss']:.5f}",
            (row["epoch"], row["eval_loss"]),
            xytext=(14 if row["epoch"] == 2 else 0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=INK,
        )
    for ax in (a, b):
        ax.set_xlim(0, 3.25)
        ax.set_xticks(range(4))
        ax.set_xlabel("训练轮次")
        ax.grid(axis="y", lw=0.55, color="#D6DFE5")
    fig.text(
        0.035,
        0.027,
        "训练集 1,816 条指令，验证集 141 条。验证损失不能换算为整题抽取正确率。",
        color=GRAY,
        fontsize=8,
    )
    finish(fig, out, "training")


def comparison(data, out):
    fig, (a, b) = canvas(
        "NaCathode   |   两个模型在相同短文本上的抽取表现",
        "31 篇留出论文，共 74 题、109 条参考测量。参考来自 Plus 的页图抽取与文本对齐，结果仅供探索。",
    )
    fig.subplots_adjust(left=0.123, right=0.957, wspace=0.46)
    a.set_title("A   按题型统计整题一致率", loc="left")
    b.set_title("B   逐步增加字段的记录召回率", loc="left")
    cats = dict(
        simple="普通单值",
        multi="多材料",
        rates="多条件",
        distractor="同单位干扰",
        long="长段落",
        absent="指标缺失",
    )
    fields = dict(
        value_unit="数值和单位", core="再匹配材料\n和指标", complete="再匹配倍率\n和循环次数"
    )
    for ax, names in [(a, cats), (b, fields)]:
        pct(ax)
        ax.set_xlim(0, 1.26)
        ax.set_yticks(range(len(names) - 1, -1, -1), list(names.values()))
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(labelsize=8)
        for i, (g, label, c) in enumerate(
            [("plus", "Qwen3.7-Plus", GOLD), ("ft14", "微调 Qwen3-14B", BLUE)]
        ):
            for j, k in enumerate(names):
                s = data[g]["by_category"][k] if ax is a else data[g]["overall"]
                hits, n = (s["correct"], s["n"]) if ax is a else (s[k], s["expected"])
                y = len(names) - 1 - j + (0.18 if not i else -0.18)
                ax.barh(
                    y,
                    hits / n,
                    height=0.32,
                    color=c,
                    edgecolor="white",
                    lw=0.3,
                    hatch="///" if i else "",
                    label=label if not j else None,
                )
                ax.text(hits / n + 0.014, y, f"{hits}/{n}", va="center", fontsize=8, color=INK)
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.008),
    )
    finish(fig, out, "comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    setup()
    plt.rcParams["pdf.fonttype"] = 3
    args.out.mkdir(parents=True, exist_ok=True)
    training(load(DOC / "training.json"), args.out)
    comparison(load(DOC / "results.json"), args.out)
    for stem in ("training", "comparison"):
        svg = args.out / f"{stem}.svg"
        svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))
