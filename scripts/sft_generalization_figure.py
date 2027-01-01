"""Render publication figures from aggregate metrics only."""

import argparse
import json
from pathlib import Path

from scripts.v14_figures import BLUE, GOLD, GRAY, INK, finish, pct, plt, setup

DOC = Path("docs/sft-generalization")
NAMES = dict(
    simple="普通单值",
    multi="多材料",
    rates="多条件",
    pct="同单位干扰",
    long="长文本",
    absent="指标缺失",
)


def plot(data, out):
    setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 4.6))
    fig.subplots_adjust(left=0.115, right=0.945, bottom=0.19, top=0.753, wspace=0.46)
    fig.text(0.023, 0.928, "NaCathode    100 篇留出论文的短文本抽取", fontsize=14, weight="bold")
    fig.text(
        0.023,
        0.853,
        "每篇一题，两个模型使用相同片段与提示词。记录匹配不受输出顺序影响。",
        fontsize=9,
        color=GRAY,
    )
    for ax in (a, b):
        pct(ax)
        ax.set_xlim(0, 1.18)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    a.set_title("A   整题一致率", loc="left")
    b.set_title("B   目标记录召回率", loc="left")
    a.set_yticks(range(5, -1, -1), list(NAMES.values()))
    fields = {
        "value_unit": "数值和单位",
        "core": "再匹配材料\n和指标",
        "complete": "再匹配倍率\n和循环次数",
    }
    b.set_yticks(range(2, -1, -1), list(fields.values()))
    for k, (g, label, color) in enumerate([("B", "微调 4B", BLUE), ("C", "Qwen3.7-Plus", GOLD)]):
        s = data[g]["overall"]
        for ax, values in (
            (a, [(d["correct"], d["n"]) for d in (data[g]["by_category"][cat] for cat in NAMES)]),
            (b, [(s[field], s["expected"]) for field in fields]),
        ):
            for j, (hits, n) in enumerate(values):
                y = len(values) - j - 1 + (0.18 if k == 0 else -0.18)
                frac = hits / n
                ax.barh(
                    y,
                    frac,
                    height=0.32,
                    color=color,
                    edgecolor="white",
                    lw=0.3,
                    hatch="///" if k else "",
                    label=label if j == 0 else None,
                )
                ax.text(frac + 0.018, y, f"{hits}/{n}", va="center", fontsize=8, color=INK)
    a.legend(loc="upper center", bbox_to_anchor=(1.18, -0.137), ncol=2, frameon=False, fontsize=9)
    out.mkdir(parents=True, exist_ok=True)
    finish(fig, out, "generalization")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(json.loads((DOC / "results.json").read_bytes()), args.out)
