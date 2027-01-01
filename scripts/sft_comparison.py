"""Prepare and score the fixed, single-target NaCathode development comparison offline."""

import argparse
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from scripts.prepare_bailian_sft import build, check, digest

SOURCE = Path("outputs/training/nacathode-sft-v1/data")
VAL_SHA = "79e55d37a1081109717131c8b08a27562277b6031cac54dc33e5b8b0a7902aa8"
TRAIN_SHA = "cddd43bd25f373fe615f4cff33bf8b6b9c535e4684eeb06d8c96fcbd0c8c2ff1"
FIELDS = {"material_mention", "property", "value", "unit", "c_rate", "cycle_number"}
MAX_NEW = 256
RATES = {"B": (Decimal("0.3"), Decimal("1.2")), "C": (Decimal(2), Decimal(8))}


def charge(group, inputs, outputs):
    check(all(type(n) is int and n >= 0 for n in (inputs, outputs)), "bad usage")
    a, b = RATES[group]
    return (a * inputs + b * outputs) / 1_000_000


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def split(blob):
    prompts, targets = [], {}
    for i, line in enumerate(blob.splitlines(), 1):
        system, question, answer = json.loads(line)["messages"]
        check(
            [x["role"] for x in (system, question, answer)] == ["system", "user", "assistant"],
            "roles",
        )
        messages = [system, question]
        key = f"dev-{i:03d}"
        h = digest(encode(messages))
        prompts.append(dict(key=key, sha256=h, messages=messages))
        truth = json.loads(answer["content"])["measurements"]
        check(len(truth) <= 1 and all(valid(x) for x in truth), "unexpected target")
        targets[key] = truth
    check(len({p["sha256"] for p in prompts}) == len(prompts), "duplicate prompt")
    return prompts, targets


def freeze(dest):
    blobs, stats = build()
    for part, expected in (("train", TRAIN_SHA), ("val", VAL_SHA)):
        check(
            blobs[part] == (SOURCE / f"nacathode-{part}.jsonl").read_bytes()
            and digest(blobs[part]) == expected,
            "training input drift",
        )
    prompts, refs = split(blobs["val"])
    blob = b"".join(encode(p) + b"\n" for p in prompts)
    labels = encode(refs)
    byte_max = max(len(encode(p["messages"])) for p in prompts)
    check(byte_max < 900, "review input reservation")
    manifest = dict(
        validation=stats["val"],
        prompts_sha256=digest(blob),
        labels_sha256=digest(labels),
        max_prompt_bytes=byte_max,
        temperature=0,
        max_new_tokens=MAX_NEW,
        estimated_reserve_yuan={g: str(len(prompts) * charge(g, 1024, MAX_NEW)) for g in RATES},
        scorer_sha256=digest(Path(__file__).read_bytes()),
    )
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, data in (
        ("prompts.jsonl", blob),
        ("references.json", labels),
        ("plan.json", encode(manifest)),
    ):
        with (dest / name).open("xb") as f:
            f.write(data)
    return manifest


def read_prompts(dest):
    manifest = json.loads((dest / "plan.json").read_bytes())
    data = (dest / "prompts.jsonl").read_bytes()
    check(manifest["prompts_sha256"] == digest(data), "prompt drift")
    prompts = [json.loads(line) for line in data.splitlines()]
    check(
        len(prompts) == 95
        and all(
            digest(encode(p["messages"])) == p["sha256"]
            and [m["role"] for m in p["messages"]] == ["system", "user"]
            for p in prompts
        ),
        "inputs",
    )
    return prompts


def normalized(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", "", re.sub("[−‐‑‒–—]", "-", s))


def unit(s):
    u = normalized(s).replace("·", "").replace("⋅", "")
    return {"mAhg-1": "mAh/g", "mAhg^-1": "mAh/g", "Whkg-1": "Wh/kg", "Whkg^-1": "Wh/kg"}.get(u, u)


def numeric(v):
    if type(v) not in (int, float, str):
        return None
    try:
        n = Decimal(str(v))
        return n if n.is_finite() and -100 <= n.adjusted() <= 100 else None
    except InvalidOperation:
        return None


def valid(item):
    return (
        isinstance(item, dict)
        and set(item) == FIELDS
        and all(normalized(item[k]) for k in ("material_mention", "property", "unit"))
        and all(
            (k != "value" and item[k] is None)
            or (type(item[k]) in (int, float) and numeric(item[k]) is not None)
            for k in ("value", "c_rate", "cycle_number")
        )
        and (item["cycle_number"] is None or item["cycle_number"] % 1 == 0)
    )


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate keys")
    return obj


def invalid_number(_):
    raise ValueError("non-JSON constant")


def score(text, truth):
    """One reference or none. A surplus prediction cannot earn a complete hit."""
    check(len(truth) <= 1, "multiple targets unsupported")
    try:
        obj = json.loads(text, object_pairs_hook=unique, parse_constant=invalid_number)
        parsed = True
    except (ValueError, TypeError, RecursionError):
        parsed, obj = False, None
    rows = obj.get("measurements") if isinstance(obj, dict) else None
    schema = isinstance(rows, list) and set(obj) == {"measurements"} and all(map(valid, rows))
    out = dict(json_ok=parsed, schema_ok=schema)
    if not truth:
        empty = schema and rows == []
        out.update(empty=empty, false_fill=isinstance(rows, list) and bool(rows), correct=empty)
        out["missing_invalid"] = not empty and not out["false_fill"]
        return out
    t = truth[0]
    v = rows[0] if isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict) else {}
    out["material"] = normalized(v.get("material_mention")) == normalized(t["material_mention"])
    out["property"] = normalized(v.get("property")) == normalized(t["property"])
    val, ref = numeric(v.get("value")), numeric(t["value"])
    out["value"] = val == ref
    out["unit"] = unit(v.get("unit")) == unit(t["unit"])
    out["value_unit"] = out["value"] and out["unit"]
    out["value_unit_1pct"] = (
        out["unit"] and val is not None and abs(val - ref) <= abs(ref) * Decimal(".01")
    )
    out["core"] = out["material"] and out["property"] and out["value_unit"]
    for k in ("c_rate", "cycle_number"):
        if t[k] is None:
            out[k + "_null"] = k in v and v[k] is None
        else:
            out[k + "_given"] = numeric(v.get(k)) == numeric(t[k])
    out["complete"] = out["core"] and all(
        x for k, x in out.items() if k.endswith(("_null", "_given"))
    )
    out["strict_complete"] = out["complete"] and schema
    out["correct"] = out["complete"]
    return out


def summarize(rows):
    denom, hits = Counter(), Counter()
    for row in rows:
        denom.update(row.keys())
        hits.update(row)
    return {k: [int(hits[k]), denom[k]] for k in sorted(denom)}


def report(dest, groups):
    prompts = read_prompts(dest / "input")
    manifest = json.loads((dest / "input/plan.json").read_bytes())
    raw = (dest / "input/references.json").read_bytes()
    check(
        digest(raw) == manifest["labels_sha256"]
        and digest(Path(__file__).read_bytes()) == manifest["scorer_sha256"],
        "reference or scorer drift",
    )
    refs = json.loads(raw)
    result, scores = {}, {}
    for g in groups:
        rows, times, counts = {}, [], Counter()
        for p in prompts:
            key = p["key"]
            rec = json.loads((dest / g / (key + ".json")).read_bytes())
            check(
                (rec["group"], rec["key"], rec["sha256"]) == (g, key, p["sha256"]),
                "response mismatch",
            )
            counts.update({k: rec[k] for k in ("input_tokens", "output_tokens")})
            check(math.isfinite(rec["seconds"]) and rec["seconds"] >= 0, "latency")
            times.append(rec["seconds"])
            counts["truncated"] += int(rec["finish"] == "length")
            rows[key] = score(rec["text"], refs[key])
        scores[g] = rows
        cost = (
            str(charge(g, counts["input_tokens"], counts["output_tokens"])) if g in RATES else None
        )
        result[g] = dict(
            metrics=summarize(rows.values()),
            usage=dict(counts),
            estimated_yuan=cost,
            median_s=statistics.median(times),
            p95_s=sorted(times)[math.ceil(0.95 * len(times)) - 1],
            by_property={
                prop: summarize(
                    [rows[k] for k, r in refs.items() if r and r[0]["property"] == prop]
                )["complete"]
                for prop in sorted({r[0]["property"] for r in refs.values() if r})
            },
        )
    for g in groups:
        if g == "B" or "B" not in groups:
            continue
        result["B_vs_" + g] = dict(
            Counter(
                ("both" if a else "neither") if a == b else ("B_only" if b else g + "_only")
                for key in refs
                for a, b in [(scores[g][key]["correct"], scores["B"][key]["correct"])]
            )
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "report"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--groups", choices=("ABC", "BC", "A"), default="ABC")
    args = parser.parse_args()
    output = (
        freeze(args.directory / "input")
        if args.action == "prepare"
        else report(args.directory, args.groups)
    )
    print(json.dumps(output, indent=2))
