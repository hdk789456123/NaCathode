"""Render a supplemental figure from the published post hoc counts."""

import argparse
import json
from pathlib import Path

from scripts.v14_figures import BLUE, GOLD, GRAY, finish, plt, setup


def plot(data, out):
    setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.1, 3.6))
    fig.subplots_adjust(left=0.14, right=0.968, top=0.746, bottom=0.25, wspace=0.55)
    fig.text(0.024, 0.915, "NaCathode   /   匹配条件与问答证据覆盖", fontsize=13, weight="bold")
    a.set_title("A    同一批 200 个抽取目标", loc="left")
    b.set_title("B    全库问答的 40 个数值目标", loc="left")
    t = data["extraction"]["total"]
    for j, key in enumerate(["_basic", ""]):
        for col, delta, arm in [(BLUE, 0.17, "PDF"), (GOLD, -0.17, "MD")]:
            v = t[arm + key]
            y = 1 - j + delta
            a.barh(y, v, color=col, height=0.28)
            a.text(
                v - 4,
                y,
                f"{v}  ({v / t['targets']:.1%})",
                ha="right",
                va="center",
                color="white",
                fontsize=9,
                weight="bold",
            )
    a.set_yticks([1, 0], ["基础字段", "加实验条件"])
    a.set_xlim(0, 200)
    a.set_xticks([0, 50, 100, 150, 200])
    a.set_ylim(-0.48, 1.48)
    for i, (color, name) in enumerate([(BLUE, "PDF 页图"), (GOLD, "结构化正文")]):
        a.text(0.03 + i * 0.44, -0.245, "■ " + name, transform=a.transAxes, color=color, fontsize=9)
    q = data["qa"]
    below = [q["n"], q["totals"]["cited"], q["totals"]["number"], q["totals"]["hit"]]
    b.set_xlim(0, 40)
    b.set_xticks([0, 10, 20, 30, 40])
    for j, v in enumerate(below):
        y = 3 - j
        b.barh(y, 40, color="#E4EDF2", height=0.62)
        b.barh(y, v, color=BLUE if j == 3 else "#536F83", height=0.62)
        b.text(v - 0.8, y, str(v), va="center", ha="right", color="white", weight="bold")
    b.set_yticks([3, 2, 1, 0], ["全部目标", "引用含目标论文", "证据含目标数字", "答案命中目标"])
    for ax in (a, b):
        ax.grid(axis="x", linewidth=0.6, color="#D6DFE5")
        ax.tick_params(length=0, pad=4)
    b.text(
        0, -0.245, "其中 9 个追问目标未找回参考论文", transform=b.transAxes, fontsize=9, color=GRAY
    )
    fig.text(
        0.025,
        0.028,
        "基础字段包括样品、指标、单位和数值。证据中出现数字仅用于定位问题，答案得分沿用首轮评阅。",
        color=GRAY,
        fontsize=8.6,
    )
    out.mkdir(parents=True, exist_ok=True)
    finish(fig, out, "diagnostics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    plot(json.loads(Path("docs/v14-analysis/analysis.json").read_bytes()), parser.parse_args().out)
