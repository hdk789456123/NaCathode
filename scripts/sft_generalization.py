"""Offline protocol for the paper-disjoint NaCathode extraction challenge."""

import argparse
import json
import math
import re
import statistics
from collections import Counter
from decimal import Decimal
from pathlib import Path

from scripts.prepare_nacathode_sft import SYSTEM, UNITS, key, sources
from scripts.sft_comparison import (
    charge,
    check,
    digest,
    encode,
    invalid_number,
    normalized,
    numeric,
    unique,
    unit,
    valid,
)

QUOTAS = dict(simple=20, multi=20, rates=20, pct=15, long=15, absent=10)
MAX_NEW = 768
MAX_INPUT = 2048
SFT = Path("training/lora/data_pdf_v6")


def name(s, loose=True):
    if loose and isinstance(s, str):
        s = re.sub(r"\s+(?:cathode(?: material)?|electrode|composition)\s*$", "", s, flags=re.I)
    return normalized(s)


def equal(a, b, mode):
    if not isinstance(a, dict):
        return False
    if numeric(a.get("value")) != numeric(b["value"]) or unit(a.get("unit")) != unit(b["unit"]):
        return False
    if mode == "value_unit":
        return True
    if normalized(a.get("property")) != normalized(b["property"]):
        return False
    if name(a.get("material_mention"), mode != "exact") != name(
        b["material_mention"], mode != "exact"
    ):
        return False
    if mode == "core":
        return True
    for k in ("c_rate", "cycle_number"):
        if k not in a or (a[k] is not None if b[k] is None else numeric(a[k]) != numeric(b[k])):
            return False
    return True


def matches(predictions, truth, mode):
    # Equality is transitive for each fixed mode. Consume each matching item at most once.
    available = list(predictions)
    hits = 0
    for ref in truth:
        for i, item in enumerate(available):
            if equal(item, ref, mode):
                available.pop(i)
                hits += 1
                break
    return hits


def score(text, truth):
    try:
        obj = json.loads(text, parse_constant=invalid_number, object_pairs_hook=unique)
        parsed = True
    except (TypeError, ValueError, RecursionError):
        obj = None
        parsed = False
    raw = obj.get("measurements") if isinstance(obj, dict) else None
    rows = raw if isinstance(raw, list) else []
    schema = isinstance(raw, list) and set(obj) == {"measurements"} and all(map(valid, rows))
    hits = {
        mode: matches(rows, truth, mode) for mode in ("exact", "complete", "core", "value_unit")
    }
    return dict(
        json_ok=int(parsed),
        schema_ok=int(schema),
        expected=len(truth),
        predicted=len(rows),
        correct=int(len(rows) == len(truth) == hits["complete"] and (bool(truth) or schema)),
        exact_correct=int(len(rows) == len(truth) == hits["exact"] and (bool(truth) or schema)),
        missing=int(not truth),
        false_fill=int(not truth and bool(rows)),
        invalid_empty=int(not truth and not rows and not schema),
        short=int(len(rows) < len(truth)),
        extra=int(len(rows) > len(truth)),
        **hits,
    )


def summarize(rows):
    total = Counter()
    for r in rows:
        total.update(r)
    denominator = total["expected"] + total["predicted"]
    return dict(
        n=len(rows),
        **total,
        record_f1=round(2 * total["complete"] / denominator, 6) if denominator else None,
    )


def exclusions():
    manifest = json.loads((SFT / "file_manifest.json").read_bytes())
    for file, h in manifest.items():
        check(digest((SFT / file).read_bytes()) == h, "SFT source drift")
    split = json.loads((SFT / "split_manifest.json").read_bytes())
    used = set(split["train"] + split["val"])
    check(len(used) == 480, "SFT exclusions")
    for d in ("docs/v14-results", "docs/v13-results", "docs/stage3-independent"):
        for file in Path(d).rglob("*"):
            if file.suffix in (".csv", ".md", ".json", ".jsonl"):
                used.update(re.findall(r"\bP\d+\b", file.read_text()))
    g4 = Path("outputs/stage4-v6/g4")
    for filename in ("blind-key.jsonl", "desk-key.jsonl", "links.jsonl", "review.csv"):
        used.update(re.findall(r"\bP\d+\b", (g4 / filename).read_text()))
    excerpts = set()
    for part in ("train", "val"):
        for line in (SFT / f"{part}.jsonl").read_bytes().splitlines():
            q = json.loads(line)["messages"][1]["content"]
            excerpts.add(key(q.split("\nExcerpt:\n", 1)[1]).casefold())
    return used, excerpts


def freeze(dest):
    chosen = json.loads((dest / "selection.json").read_bytes())
    used, excerpts = exclusions()
    papers, _, chunks, _ = sources()
    check(Counter(r["category"] for r in chosen) == QUOTAS, "quotas")
    check(len({r["paper_id"] for r in chosen}) == 100, "duplicate paper")
    wanted = {r["chunk_id"] for r in chosen}
    pool = {}
    with chunks.open() as f:
        for row in map(json.loads, f):
            if row["metadata"]["chunk_id"] in wanted:
                pool[row["metadata"]["chunk_id"]] = row
    refs, inputs = {}, []
    for i, r in enumerate(chosen, 1):
        p = r["paper_id"]
        check(p in papers and p not in used, "overlap")
        row = pool[r["chunk_id"]]
        m = row["metadata"]
        check(
            m["paper_id"] == p
            and m["page"] == r["page"]
            and m["source_sha256"] == papers[p]["pdf_sha256"],
            "identity",
        )
        t = r["excerpt"]
        check(
            t in row["page_content"]
            and not re.search(r"[\x00-\x1f]|https?://|<\||[\w.]+@[\w.]+\.[a-z]{2,}", t),
            "unbound or unsafe excerpt",
        )
        canon = key(t).casefold()
        check(not any(x in canon or canon in x for x in excerpts), "duplicate span")
        excerpts.add(canon)
        prop = r["property"]
        cat = r["category"]
        truth = r["truth"]
        check(
            all(
                valid(a)
                and a["property"] == prop
                and a["unit"] == UNITS[prop][0]
                and a["material_mention"] in t
                for a in truth
            ),
            "label",
        )
        check(len({encode(x) for x in truth}) == len(truth), "duplicate label")
        if cat == "multi":
            check(len({x["material_mention"] for x in truth}) >= 2, "multi")
        if cat == "rates":
            check(len({(x["c_rate"], x["cycle_number"]) for x in truth}) >= 2, "rates")
        if cat == "pct":
            check("%" in t and UNITS[prop][0] == "%", "unit distractor")
        if cat == "long":
            check(len(t) >= 550, "short")
        check((cat in ("pct", "absent") or truth) and (cat != "absent" or not truth), "presence")
        messages = [
            dict(role="system", content=SYSTEM),
            dict(role="user", content=f"Property: {prop} ({UNITS[prop][0]})\nExcerpt:\n{t}"),
        ]
        check(len(encode(messages)) + 128 <= MAX_INPUT and len(encode(truth)) < 1600, "size")
        uid = f"new-{i:03d}"
        inputs.append(dict(key=uid, sha256=digest(encode(messages)), messages=messages))
        refs[uid] = dict(truth=truth, category=cat)
    blob = b"".join(encode(p) + b"\n" for p in inputs)
    labels = encode(refs)
    plan = dict(
        quotas=QUOTAS,
        temperature=0,
        max_new_tokens=MAX_NEW,
        input_reserve=MAX_INPUT,
        prompts_sha256=digest(blob),
        labels_sha256=digest(labels),
        selection_sha256=digest((dest / "selection.json").read_bytes()),
        scorer_sha256=digest(Path(__file__).read_bytes()),
        base_sha256=digest(Path("scripts/sft_comparison.py").read_bytes()),
        budget_reserve=str(sum(charge(g, MAX_INPUT, MAX_NEW) for g in "BC") * 100),
        max_bytes=max(len(encode(p["messages"])) for p in inputs),
        expected=sum(len(x["truth"]) for x in refs.values()),
        missing=sum(not x["truth"] for x in refs.values()),
    )
    root = dest / "input"
    root.mkdir(mode=0o700, exist_ok=False)
    for filename, content in (
        ("prompts.jsonl", blob),
        ("references.json", labels),
        ("plan.json", encode(plan)),
    ):
        with (root / filename).open("xb") as f:
            f.write(content)
    return plan


def read_prompts(root):
    plan = json.loads((root / "plan.json").read_bytes())
    data = (root / "prompts.jsonl").read_bytes()
    check(
        digest(data) == plan["prompts_sha256"]
        and digest(Path(__file__).read_bytes()) == plan["scorer_sha256"]
        and digest(Path("scripts/sft_comparison.py").read_bytes()) == plan["base_sha256"],
        "protocol drift",
    )
    rows = [json.loads(x) for x in data.splitlines()]
    check(len(rows) == 100 and len({p["sha256"] for p in rows}) == 100, "inputs")
    for i, p in enumerate(rows, 1):
        check(
            p["key"] == f"new-{i:03d}"
            and p["sha256"] == digest(encode(p["messages"]))
            and [x["role"] for x in p["messages"]] == ["system", "user"],
            "prompt mismatch",
        )
    return rows


def report(dest):
    prompts = read_prompts(dest / "input")
    plan = json.loads((dest / "input/plan.json").read_bytes())
    data = (dest / "input/references.json").read_bytes()
    check(
        digest(data) == plan["labels_sha256"]
        and digest((dest / "selection.json").read_bytes()) == plan["selection_sha256"],
        "labels changed",
    )
    labels = json.loads(data)
    results = {}
    scores = {}
    ids = set()
    for group in "BC":
        scores[group] = {}
        times = []
        tokens = Counter()
        model = (
            json.loads((dest / "created.json").read_bytes())["output"]["deployed_model"]
            if group == "B"
            else "qwen3.7-plus"
        )
        for p in prompts:
            uid = p["key"]
            path = dest / group / uid
            raw = json.loads(path.with_suffix(".raw").read_bytes())
            intent = json.loads(path.with_suffix(".intent").read_bytes())
            rec = json.loads(path.with_suffix(".json").read_bytes())
            payload = dict(
                messages=p["messages"], model=model, temperature=0, max_tokens=MAX_NEW, stream=False
            )
            if group == "C":
                payload["enable_thinking"] = False
            check(
                digest(encode(payload)) == intent["request_sha256"]
                and raw["id"] not in ids
                and raw["model"] == model,
                "request mismatch",
            )
            ids.add(raw["id"])
            check(
                (rec["group"], rec["key"], rec["sha256"]) == (group, uid, p["sha256"])
                and rec["text"] == raw["choices"][0]["message"]["content"],
                "reply mismatch",
            )
            scores[group][uid] = score(rec["text"], labels[uid]["truth"])
            times.append(rec["seconds"])
            u = raw["usage"]
            check(u["prompt_tokens"] + u["completion_tokens"] == u["total_tokens"], "billing")
            tokens.update(
                dict(
                    inputs=u["prompt_tokens"],
                    outputs=u["completion_tokens"],
                    truncated=int(raw["choices"][0]["finish_reason"] == "length"),
                )
            )
        results[group] = dict(
            overall=summarize(scores[group].values()),
            by_category={
                cat: summarize(
                    [s for k, s in scores[group].items() if labels[k]["category"] == cat]
                )
                for cat in QUOTAS
            },
            tokens=dict(tokens),
            estimated_yuan=str(charge(group, tokens["inputs"], tokens["outputs"])),
            median_s=statistics.median(times),
            p95_s=sorted(times)[math.ceil(0.95 * len(times)) - 1],
        )
    results["paired"] = dict(
        Counter(
            ("both" if b else "neither") if b == c else ("B_only" if b else "C_only")
            for k in labels
            for b, c in [(scores["B"][k]["correct"], scores["C"][k]["correct"])]
        )
    )
    total = sum(Decimal(results[g]["estimated_yuan"]) for g in "BC")
    check(
        total == Decimal(json.loads((dest / "completed.json").read_bytes())["estimated_yuan"])
        and total <= 2,
        "cost mismatch",
    )
    results["estimated_yuan"] = str(total)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "report"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps((freeze if args.action == "prepare" else report)(args.directory), indent=2))
