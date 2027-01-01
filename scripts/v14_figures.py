"""Regenerate vector figures from public counts alone. No credentials or corpus required."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

DOC = Path("docs/v14-results")
BLUE, GOLD, INK, GRAY = "#155F85", "#A54A13", "#1E3446", "#526475"


def setup():
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next(
        (
            f
            for f in (
                "PingFang SC",
                "Heiti SC",
                "Noto Sans CJK SC",
                "Microsoft YaHei",
                "Source Han Sans SC",
            )
            if f in fonts
        ),
        None,
    )
    if not cjk:
        raise RuntimeError("A Chinese font such as Noto Sans CJK SC is required.")
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", cjk],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "xtick.color": GRAY,
            "ytick.color": INK,
            "axes.edgecolor": "#9BAEBB",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.axisbelow": True,
            "svg.hashsalt": "nacathode-v14-1",
            "svg.fonttype": "path",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def pct(ax):
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.50, 0.75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", lw=0.55, color="#D6DFE5")
    ax.tick_params(length=0, pad=5)


def finish(fig, out, name):
    fig.savefig(out / (name + ".svg"), metadata={"Date": None})
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot(data, out):
    setup()
    out.mkdir(exist_ok=True, parents=True)
    q = data["qa"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.65, 3.25))
    fig.subplots_adjust(left=0.125, right=0.97, bottom=0.25, top=0.75, wspace=0.59)
    fig.text(
        0.028, 0.923, "NaCathode   /   抽取目标命中率与全库问答得分", fontsize=12, weight="bold"
    )
    a.set_title("A    两种输入的配对抽取", loc="left")
    b.set_title("B    主系统分题型得分", loc="left")
    pct(a)
    pct(b)
    for j, cohort in enumerate(["original", "added", "combined"]):
        for k, key in enumerate(["PDF", "MD"]):
            d = data["extraction"][cohort][key]
            y = 2 - j + (0.19 if k == 0 else -0.19)
            val = d["hits"] / d["targets"]
            color = [BLUE, GOLD][k]
            a.barh(
                y,
                val,
                height=0.32,
                color=color,
                hatch=None if not k else "////",
                edgecolor="white",
                lw=0.3,
            )
            a.text(
                val - 0.025 if val > 0.31 else val + 0.025,
                y,
                f"{d['hits']}/{d['targets']}",
                ha="right" if val > 0.31 else "left",
                va="center",
                color="white" if val > 0.31 else INK,
                bbox=dict(facecolor=color, edgecolor="none", pad=0.35) if val > 0.31 else None,
                weight="bold",
                fontsize=8.5,
            )
    a.set_yticks([2, 1, 0], ["原 6 篇", "新增 6 篇", "合计 12 篇"])
    a.set_ylim(-0.5, 2.5)
    for j, key in enumerate(["single", "multi", "history", "limit"]):
        d = q["kind"][key]
        v = d["grade"] / d["n"]
        y = 3 - j
        b.barh(y, v, height=0.57, color=BLUE)
        b.text(
            v - 0.025 if v > 0.4 else v + 0.025,
            y,
            f"{d['grade']:g}/{d['n']}",
            ha="right" if v > 0.4 else "left",
            va="center",
            weight="bold",
            color="white" if v > 0.4 else INK,
        )
    b.set_yticks([3, 2, 1, 0], ["单项查值", "双目标", "固定追问", "限制辨析"])
    b.set_ylim(-0.55, 3.55)
    fig.text(
        0.028,
        0.071,
        "A  每组上条为 PDF 页图，下条为结构化正文。B  每题 1 分，双目标各占一半。均为 AI 辅助探索。",
        fontsize=8.4,
    )
    finish(fig, out, "quality")

    plot_ablation(q, out)


def plot_ablation(q, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.65, 3.35))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.25, top=0.735, wspace=0.34)
    fig.text(0.026, 0.922, "NaCathode   /   相同 8 道题的单项消融", fontsize=12, weight="bold")
    labels = ["完整配置", "关闭 Query 增强", "关闭 CRAG", "关闭 Self-RAG", "关闭 LLM Judge"]
    arms = ["matched", "no_query", "no_crag", "no_self", "no_judge"]
    for j, (ax, field, title) in enumerate(
        zip(
            axes,
            ["grade", "median_s", "cny"],
            ["得分（满分 8）", "耗时中位数（秒）", "每题估价（元）"],
            strict=True,
        )
    ):
        ax.set_title(title, loc="left")
        vals = [q["groups"][k][field] / (8 if field == "cny" else 1) for k in arms]
        for i, v in enumerate(vals):
            color = BLUE if i == 0 else GRAY
            ax.hlines(4 - i, 0, v, color=color, lw=1.4)
            ax.plot(v, 4 - i, marker="s" if i == 0 else "o", color=color, ms=5)
            ax.annotate(
                format(v, ["g", ".1f", ".3f"][j]),
                (v, 4 - i),
                xytext=(6, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.5,
                color=color,
            )
        ax.set_yticks([4, 3, 2, 1, 0], labels if not j else [""] * 5)
        ax.set_ylim(-0.55, 4.55)
        ax.set_xlim(0, 8 if j == 0 else 1.45 * max(vals))
        if j == 0:
            ax.set_xticks([0, 2, 4, 6, 8])
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="x", color="#D6DFE5", lw=0.5)
    fig.text(
        0.026,
        0.076,
        "各组每题运行一次。后三组各有一次规划失败，计零分。五组共同完成的 7 题均得 4 分。",
        fontsize=8.4,
    )
    finish(fig, out, "ablation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plot(json.loads((DOC / "aggregate.json").read_bytes()), args.out)
