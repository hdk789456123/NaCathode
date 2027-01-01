"""Offline, two-arm short-text evaluation. No credentials or network operations."""

import argparse
import json
import math
import statistics
from collections import Counter
from decimal import Decimal
from pathlib import Path

from scripts import sft_comparison, sft_generalization
from scripts.prepare_nacathode_sft import SYSTEM
from scripts.sft_comparison import check, digest, encode
from scripts.sft_generalization import MAX_INPUT, MAX_NEW, score, summarize

MANIFEST = "e3e4e12f196a494d85ab9441b9737aaa1fa3c9420087048492ceb3fa9810afdd"
RATES = {"plus": (2, 8), "ft14": (1, 4)}
TYPES = dict(simple=21, multi=20, rates=9, distractor=4, long=8, absent=12)
BASELINE = "qwen3.7-plus"
LIMIT = Decimal("2")


def load(path):
    return json.loads(path.read_bytes())


def charge(group, inputs, outputs):
    check(type(inputs) is int and 0 < inputs <= MAX_INPUT, "input usage")
    check(type(outputs) is int and 0 <= outputs <= MAX_NEW, "output usage")
    a, b = RATES[group]
    return Decimal(a * inputs + b * outputs) / 1_000_000


def split(messages):
    system, question, answer = messages
    check(system == {"role": "system", "content": SYSTEM}, "unknown instruction")
    check(
        set(question) == {"role", "content"}
        and question["role"] == "user"
        and question["content"].startswith("Property: ")
        and question["content"].count("\nExcerpt:\n") == 1,
        "unexpected user input",
    )
    check(answer["role"] == "assistant", "reference role")
    truth = json.loads(answer["content"])["measurements"]
    check(score(answer["content"], truth)["schema_ok"], "invalid reference")
    return [system, question], truth


def prepare(root):
    data = root / "data"
    manifest = data / "file_manifest.json"
    check(digest(manifest.read_bytes()) == MANIFEST, "unrecognized training package")
    for name, h in load(manifest).items():
        check(digest((data / name).read_bytes()) == h, "file drift")
    ids = load(data / "split_manifest.json")
    check(sum(map(len, ids.values())) == len(set().union(*ids.values())), "paper overlap")
    prompts = []
    refs = {}
    lines = (data / "test.jsonl").read_bytes().splitlines()
    metadata = (data / "test.sources.jsonl").read_bytes().splitlines()
    for n, (line, src) in enumerate(zip(lines, metadata, strict=True), 1):
        m = json.loads(src)
        msg, truth = split(json.loads(line)["messages"])
        check(
            n == m["line"] and digest(line) == m["sha256"] and len(truth) == m["measurements"],
            "misaligned",
        )
        uid = f"eval-{n:03d}"
        prompts.append(dict(key=uid, sha256=digest(encode(msg)), messages=msg))
        refs[uid] = dict(category=m["kind"], paper=m["paper_id"], truth=truth)
    check(
        set(ids["test"]) == {r["paper"] for r in refs.values()} and len(ids["test"]) == 31,
        "paper IDs",
    )
    check(
        Counter(r["category"] for r in refs.values()) == TYPES
        and sum(len(r["truth"]) for r in refs.values()) == 109,
        "composition",
    )
    check(len({p["sha256"] for p in prompts}) == len(prompts) == 74, "prompt count")
    bound = sum(charge(g, MAX_INPUT, MAX_NEW) for g in RATES) * len(prompts)
    check(bound <= LIMIT, "budget")
    plan = dict(
        baseline=BASELINE,
        candidate="qwen3-14b LoRA",
        categories=TYPES,
        questions=len(prompts),
        papers=len(ids["test"]),
        records=109,
        source_manifest_sha256=MANIFEST,
        prompts_sha256=digest(encode(prompts)),
        references_sha256=digest(encode(refs)),
        scoring={
            Path(s.__file__).name: digest(Path(s.__file__).read_bytes())
            for s in (sft_comparison, sft_generalization)
        },
        temperature=0,
        max_tokens=MAX_NEW,
        enable_thinking=False,
        input_reserve=MAX_INPUT,
        rates_per_million=RATES,
        reserve_cny=str(bound),
        limit_cny=str(LIMIT),
    )
    return prompts, refs, plan


def freeze(root):
    prompts, refs, plan = prepare(root)
    dest = root / "evaluation"
    dest.mkdir(mode=0o700)
    for name, data in [("prompts", prompts), ("references", refs), ("plan", plan)]:
        with (dest / (name + ".json")).open("xb") as f:
            f.write(encode(data))
    return plan


def read_prompts(dest):
    plan = load(dest / "plan.json")
    prompts = load(dest / "prompts.json")
    check(len(prompts) == 74 and digest(encode(prompts)) == plan["prompts_sha256"], "input drift")
    return prompts


def payload(model, p):
    return dict(
        model=model,
        messages=p["messages"],
        max_tokens=MAX_NEW,
        temperature=0,
        stream=False,
        enable_thinking=False,
    )


def parse(raw, model, group):
    check(
        raw["model"] == model and len(raw["choices"]) == 1 and raw["id"],
        "unexpected model or response",
    )
    choice = raw["choices"][0]
    msg = choice["message"]
    u = raw["usage"]
    check(
        not msg.get("reasoning_content")
        and not (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "thinking enabled",
    )
    check(
        isinstance(msg["content"], str) and choice["finish_reason"] in ("stop", "length"),
        "bad completion",
    )
    i, o = u["prompt_tokens"], u["completion_tokens"]
    check(i + o == u["total_tokens"], "token mismatch")
    return msg["content"], charge(group, i, o)


def aggregate(rows):
    s = summarize(rows)
    s["condition_mismatch"] = s["core"] - s["complete"]
    s["precision"] = round(s["complete"] / s["predicted"], 6) if s["predicted"] else None
    s["recall"] = round(s["complete"] / s["expected"], 6) if s["expected"] else None
    return s


def report(root):
    dest = root / "evaluation"
    prompts, refs, plan = prepare(root)
    check(
        encode(plan) == (dest / "plan.json").read_bytes()
        and read_prompts(dest) == prompts
        and load(dest / "references.json") == refs,
        "plan drift",
    )
    created = load(dest / "created.json")["output"]
    terminal = load(root / "terminal.json")["output"]
    check(
        terminal["status"] == "SUCCEEDED"
        and terminal["model"] == "qwen3-14b"
        and terminal["finetuned_output"] == created["model_name"]
        and created["plan"] == "lora",
        "adapter mismatch",
    )
    models = dict(plus=BASELINE, ft14=created["deployed_model"])
    ids = set()
    results = {}
    scores = {}
    total = Decimal(0)
    for g, model in models.items():
        times = []
        usage = Counter()
        cost = Decimal(0)
        scores[g] = {}
        check(len(list((dest / g).glob("*.intent"))) == 74, "request count")
        for p in prompts:
            key = p["key"]
            path = dest / g / key
            raw = load(path.with_suffix(".raw"))
            intent = load(path.with_suffix(".intent"))
            rec = load(path.with_suffix(".json"))
            check(
                intent["request_sha256"] == digest(encode(payload(model, p)))
                and intent["key"] == key
                and intent["group"] == g
                and raw["id"] not in ids,
                "request mismatch",
            )
            ids.add(raw["id"])
            text, amount = parse(raw, model, g)
            check(
                amount == Decimal(rec["estimated_yuan"])
                and rec["seconds"] > 0
                and math.isfinite(rec["seconds"]),
                "receipt mismatch",
            )
            cost += amount
            times.append(rec["seconds"])
            scores[g][key] = score(text, refs[key]["truth"])
            u = raw["usage"]
            usage.update(
                inputs=u["prompt_tokens"],
                outputs=u["completion_tokens"],
                truncated=int(raw["choices"][0]["finish_reason"] == "length"),
            )
        total += cost
        results[g] = dict(
            overall=aggregate(scores[g].values()),
            by_category={
                cat: aggregate([s for k, s in scores[g].items() if refs[k]["category"] == cat])
                for cat in TYPES
            },
            multi_target=aggregate([s for k, s in scores[g].items() if len(refs[k]["truth"]) > 1]),
            median_s=statistics.median(times),
            p95_s=sorted(times)[math.ceil(0.95 * len(times)) - 1],
            usage=dict(usage),
            estimated_yuan=str(cost),
        )
    # Exploratory checks after scoring. Keep them separate from the fixed primary metrics.
    per_paper = Counter()
    for uid, ref in refs.items():
        per_paper[ref["paper"]] += scores["ft14"][uid]["correct"] - scores["plus"][uid]["correct"]
    results["posthoc"] = {
        "paper_wins": dict(
            Counter("ft14" if v > 0 else "plus" if v < 0 else "tie" for v in per_paper.values())
        ),
        "exclude_all_long": {
            g: aggregate([s for k, s in scores[g].items() if refs[k]["category"] != "long"])
            for g in models
        },
    }
    results["paired"] = dict(
        Counter(
            ("both" if a else "neither") if a == b else ("plus_only" if a else "ft14_only")
            for k in refs
            for a, b in [(scores["plus"][k]["correct"], scores["ft14"][k]["correct"])]
        )
    )
    check(
        total == Decimal(load(dest / "completed.json")["estimated_yuan"]) <= LIMIT
        and len(ids) == 148,
        "ledger",
    )
    results["estimated_yuan"] = str(total)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze", "report"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps((freeze if args.mode == "freeze" else report)(args.root), indent=2))
