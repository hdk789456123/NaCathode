"""Offline recount of the NaCathode supplemental experiments. Never calls a model."""

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from backend.infrastructure.eval.v13_e1_diagnostics import (
    _label,
    _state,
    compare,
    known_fields_score,
    sample_index,
)
from backend.infrastructure.eval.v13_extraction_scoring import maximum_record_pairs
from scripts.check_v13_stage7_dev import A6, record

ROOT = Path("outputs/eval/v1.4/run1")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def miss_reason(gold, predictions, index):
    """First lost match, not necessarily a causal explanation for the model's error."""

    def norm(v):
        label = _label(v.material)
        return index.get(label, label)

    close = [
        p
        for p in predictions
        if maximum_record_pairs(
            [replace(gold, conditions={})], [replace(p, conditions={}, material=gold.material)]
        )
    ]
    if not close:
        return "metric_unit_value"
    candidates = [p for p in close if norm(gold) == norm(p)]
    if not candidates:
        return "sample"
    kinds = []
    for p in candidates:
        states = {_state(k, v, p.conditions[k]) for k, v in gold.conditions.items()}
        if "conflict" in states:
            kinds.append("condition_conflict")
        elif "missing" in states:
            kinds.append("condition_missing")
        elif (
            all(_state(k, v, v) == "both_unknown" for k, v in gold.conditions.items())
            and "extra" in states
        ):
            kinds.append("unknown_reference")
        else:
            return "competition"
    return "condition_missing" if "condition_missing" in kinds else sorted(kinds)[0]


def extraction(folder, cohort):
    batch_rates = {
        x["type"]: Decimal(x["price"]) for x in read(folder / "rate.json")["prices"][0]["prices"]
    }
    check(
        (batch_rates["input_token_batch"], batch_rates["output_token_batch"]) == (1, 4),
        "Batch pricing",
    )
    aliases = defaultdict(list)
    refs = defaultdict(list)
    for x in lines(folder / "reference.jsonl"):
        check(not x["independent"] and not x["human_verified"], "AI reference only")
        p = x["paper_id"]
        refs[p].append(record(x, p, x["id"], True))
    for x in read(
        folder / ("aliases.json" if cohort == "added" else "sensitivity/sample-groups.json")
    ):
        aliases[x["paper_id"]].append(x)
    check(len(refs) == 6, "cohort size")
    receipts = {}
    for f in ["output", "error"]:
        path = folder / "batch" / (f + ".jsonl")
        if not path.exists():
            continue
        for x in lines(path):
            key = x["custom_id"]
            check(key not in receipts, "duplicate Batch row")
            receipts[key] = x
    expected = {f"E1-{a}-{p}" for p in refs for a in ("PDF", "MD")}
    check(set(receipts) <= expected, "unexpected input")
    if cohort == "added":
        attempt = read(folder / "attempt.json")
        check(
            all(sha(folder / f) == value for f, value in attempt["binding"].items()),
            "frozen E1 definition",
        )
        check(
            {x["custom_id"] for x in lines(folder / "batch/input.jsonl")} == expected, "paper IDs"
        )
        status = read(folder / "batch/status.json")
        check(status["id"] == read(folder / "submitted.json")["id"], "Batch identity")
        check(
            sha(folder / "batch/input.jsonl") == read(folder / "attempt.json")["input_sha256"],
            "Batch input",
        )
        check(
            len(receipts)
            == status["request_counts"]["completed"] + status["request_counts"]["failed"],
            "Batch receipts",
        )
    results = []
    for key in sorted(expected):
        _, arm, paper = key.split("-")
        x = receipts.get(key, {})
        body = (x.get("response") or {}).get("body") or {}
        usage = body.get("usage") or {}
        choice = (body.get("choices") or [{}])[0]
        finish = choice.get("finish_reason", "missing")
        rows = []
        if finish == "stop":
            check(
                not x.get("error")
                and x["response"]["status_code"] == 200
                and body["model"] == "qwen3.7-plus",
                "Batch provider",
            )
            try:
                rows = json.loads(choice["message"]["content"])["measurements"]
                if not isinstance(rows, list):
                    raise ValueError("schema")
            except (ValueError, TypeError, KeyError):
                finish, rows = "invalid_json", []
        preds = []
        for i, row in enumerate(rows, 1):
            try:
                pred = record(row, paper, str(i))
                maximum_record_pairs([pred], [pred])
            except (TypeError, ValueError, KeyError):
                continue
            preds.append(pred)
        gold = refs[paper]
        pairs = compare(
            gold,
            preds,
            paper_id=paper,
            groups=aliases[paper],
            ignore_extra=gold[0].conditions,
            keep_exact=True,
        )["matched"]
        check(
            len(pairs)
            == known_fields_score(gold, preds, paper_id=paper, groups=aliases[paper])["hits"],
            "match count",
        )
        matched = {m["reference"] for m in pairs}
        index = sample_index(aliases[paper], paper)
        losses = Counter(
            miss_reason(r, preds, index) if finish == "stop" else "failed"
            for r in gold
            if r.key not in matched
        )
        check(len(matched) + losses.total() == len(gold), "coverage")
        if usage:
            check(
                usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"],
                "Batch usage",
            )
        cost = None if not usage else usage["prompt_tokens"] + 4 * usage["completion_tokens"]
        results.append(
            dict(
                cohort=cohort,
                paper=paper,
                arm=arm,
                targets=len(gold),
                hits=len(matched),
                targets_by_property=dict(Counter(r.property for r in gold)),
                hits_by_property=dict(Counter(r.property for r in gold if r.key in matched)),
                losses=dict(losses),
                finish=finish,
                rows=len(rows),
                invalid=len(rows) - len(preds),
                input=usage.get("prompt_tokens"),
                output=usage.get("completion_tokens"),
                micro_cny=cost,
            )
        )
    return results


def summarize_e1(rows):
    out = {}
    for cohort in ["original", "added", "combined"]:
        selected = [r for r in rows if r["cohort"] == cohort or cohort == "combined"]
        out[cohort] = {}
        for arm in ["PDF", "MD"]:
            group = [r for r in selected if r["arm"] == arm]
            losses = sum((Counter(r["losses"]) for r in group), Counter())
            out[cohort][arm] = dict(
                **{
                    key: sum(r[key] or 0 for r in group)
                    for key in [
                        "hits",
                        "targets",
                        "rows",
                        "invalid",
                        "input",
                        "output",
                        "micro_cny",
                    ]
                },
                losses=dict(losses),
                targets_by_property=dict(
                    sum((Counter(r["targets_by_property"]) for r in group), Counter())
                ),
                hits_by_property=dict(
                    sum((Counter(r["hits_by_property"]) for r in group), Counter())
                ),
                mean_paper_recall=round(
                    statistics.mean(r["hits"] / r["targets"] for r in group), 6
                ),
                unknown_cost=sum(r["micro_cny"] is None for r in group),
                failures=sum(r["finish"] != "stop" for r in group),
            )
        out[cohort]["pdf_win_tie_loss"] = [
            sum(
                (p["hits"] > m["hits"]) - (p["hits"] < m["hits"]) == sign
                for p in selected
                if p["arm"] == "PDF"
                for m in selected
                if m["arm"] == "MD" and m["paper"] == p["paper"]
            )
            for sign in [1, 0, -1]
        ]
    check([out["original"][a]["hits"] for a in ("PDF", "MD")] == [95, 86], "original")
    return out


def table(file):
    with file.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def graph():
    path = ROOT / "graph"
    result = {}
    for name, size in [("g2", 50), ("g3", 73), ("g4", 30)]:
        rows = list(lines(path / f"{name}.jsonl"))
        review = table(path / f"{name}-review.csv")
        check(len(review) == len(rows) == size, name)
        for j, (row, vote) in enumerate(zip(rows, review, strict=True), 1):
            if name == "g2":
                check(
                    [v["key"] for v in row["items"]] == [vote["left"], vote["right"]]
                    and row["group"] == vote["stratum"]
                    and int(vote["pair"]) == j,
                    name,
                )
            else:
                check(row["measurement_id"] == vote["measurement"] and int(vote["item"]) == j, name)
                if name == "g3":
                    check(
                        row["field"] == vote["field"] and row["recovered"] == float(vote["value"]),
                        name,
                    )
        result[name] = dict(
            n=size,
            decisions=dict(Counter(v["decision"] for v in review)),
            papers=len({p for v in review for p in (v.get("papers") or v.get("paper")).split("/")}),
        )
        if name == "g3":
            result[name]["measurements"] = len({v["measurement"] for v in review})
            result[name]["fields"] = dict(Counter(v["field"] for v in review))
        if name == "g2":
            result[name]["strata"] = {
                k: dict(Counter(v["decision"] for v in review if v["stratum"] == k))
                for k in ("same", "different", "alias")
            }
    return result


def accounting(path, events):
    rates = {
        "qwen3.8-flash": ("0.8", "2.7"),
        "qwen4-max": ("10", "30"),
        "deepseek-v4.1-flash": ("2", "8"),
    }
    spend = Decimal(0)
    ids = set()
    seen = {}
    for event in events:
        kind = event["event"]
        if kind == "reserved":
            check(
                event["position"] == len(seen) + 1
                and spend == Decimal(event["previous_cny"])
                and spend + Decimal(event["reserve_cny"]) <= 28
                and len(seen) == len(ids),
                "reservation",
            )
            seen[event["position"]] = event
        elif kind == "settled":
            i = event["position"]
            raw = read(path / f"response-{i}.json")
            check({r["id"] for r in raw} == {event["id"]} and event["id"] not in ids, "receipt ID")
            ids.add(event["id"])
            (usage,) = [r["usage"] for r in raw if r.get("usage")]
            check(
                (usage["prompt_tokens"], usage["completion_tokens"])
                == (event["input"], event["output"]),
                "token count",
            )
            a, b = map(Decimal, rates[event["model"]])
            cost = (a * event["input"] + b * event["output"]) / 1000000
            spend += cost
            check(
                seen[i]["run"] == event["run"]
                and cost == Decimal(event["estimated_cny"])
                and spend == Decimal(event["sum_cny"]),
                "charge",
            )
    check(len(seen) == len(ids) <= 588, "unknown usage")
    check(read(path / "summary.json") == dict(calls=len(ids), live=True, cost=str(spend)), "total")
    return len(ids), str(spend)


def timing(row, events):
    start, end = events[0], events[-1]
    check(start["event"] == "begin" and end["event"] == "complete", "run boundaries")
    req = [e for e in events if e["event"] == "reserved"]
    paid = [e for e in events if e["event"] == "settled"]
    check(len(req) == len(paid) == row["calls"] == end["count"], "case count")
    whole = end["time"] - start["time"]
    # The runner resets Gate.start at each model call. Use the streaming request
    # anchor, not the judge's duration, to estimate when SSE first emitted text.
    stream = [e for e in req if e["component"] == "answer_generation_stream"]
    first = None
    if row.get("first") is not None and stream:
        check(len(stream) == 1, "one stream")
        call = next(e for e in paid if e["position"] == stream[0]["position"])
        first = call["time"] - call["seconds"] - start["time"] + row["first"]
        check(0 <= first <= whole and row["first"] <= call["seconds"] + 0.01, "SSE time")
    return dict(
        seconds=round(whole, 3),
        first=None if first is None else round(first, 3),
        input=sum(e["input"] for e in paid),
        output=sum(e["output"] for e in paid),
        cny=float(sum(Decimal(e["estimated_cny"]) for e in paid)),
        components=[e["component"] for e in req],
        nonstop=sum(e["finish"] not in ("stop", None) for e in paid),
        missing_app_finish=sum(e["finish"] is None for e in paid),
    )


def grade(row, case, vote):
    data = row["payload"]
    passed = row["http"] == 200 and row["events"].get("done") == 1
    targets = case["targets"]
    bits = list(map(int, vote["hits"]))
    check(len(bits) == (len(targets) or 1) and set(bits) <= {0, 1}, "scoring")
    check(passed or not any(bits), "error must count zero")
    cited = data.get("citations", [])
    keys = list(map(int, vote["support"].split("/"))) if targets else []
    check(len(keys) == len(targets), "evidence count")
    for k, ref in zip(keys, targets, strict=True):
        if k:
            check(
                1 <= k <= len(cited) and cited[k - 1]["paper_id"] == ref["paper_id"],
                "evidence binding",
            )
    resolved = [
        x["understanding"]["resolved_query"] for x in row["retrieval"] if x["understanding"]
    ]
    return dict(
        retrieval_calls=len(row["retrieval"]),
        same_doc_ids=len(row["retrieval"]) > 1
        and row["retrieval"][0]["docs"] == row["retrieval"][-1]["docs"],
        graph_present=bool(data.get("graph_rag")),
        split=any(
            len(x["understanding"]["intents"]) > 1 for x in row["retrieval"] if x["understanding"]
        ),
        step_back=any(
            bool(x["understanding"]["step_back_query"])
            for x in row["retrieval"]
            if x["understanding"]
        ),
        changed=(row.get("raw") or "").strip()
        != (data.get("result", {}).get("answer") or "").strip(),
        kind=case["kind"],
        success=passed,
        grade=sum(bits) / len(bits),
        confidence=(data.get("trust_report") or {}).get("confidence_level", "missing"),
        crag=(data.get("crag") or {}).get("decision", "off"),
        rewrote=any(q != case["query"] for q in resolved),
        targets=len(targets),
        hit=sum(bits) if targets else 0,
        evidence=sum(bool(k) for k in keys),
        supported_hits=sum(bool(k) and b for k, b in zip(keys, bits[: len(keys)], strict=True)),
        locator=vote["locator"],
        source=sum(any(c.get("paper_id") == t["paper_id"] for c in cited) for t in targets),
        degradations=len(row["errors"]),
    )


def summary(rows):
    check(rows, "empty summary")
    first = [r["first"] for r in rows if r["first"] is not None]
    durations = sorted(r["seconds"] for r in rows)
    ans = dict(
        n=len(rows),
        calls=sum(len(r["components"]) for r in rows),
        cny=round(sum(r["cny"] for r in rows), 7),
        components=dict(Counter(c for r in rows for c in r["components"])),
        first_n=len(first),
        first_median=statistics.median(first) if first else None,
        median_s=statistics.median(durations),
        p95_s=durations[math.ceil(0.95 * len(rows)) - 1],
        mean_s=round(statistics.mean(durations), 3),
    )
    for key in [
        "input",
        "output",
        "nonstop",
        "missing_app_finish",
        "grade",
        "success",
        "targets",
        "hit",
        "source",
        "evidence",
        "supported_hits",
        "rewrote",
        "degradations",
        "retrieval_calls",
        "same_doc_ids",
        "graph_present",
        "split",
        "step_back",
        "changed",
    ]:
        if key in rows[0]:
            ans[key] = sum(r[key] for r in rows)
    if "grade" in rows[0]:
        for k in ["confidence", "crag", "locator"]:
            ans[k] = dict(Counter(r[k] for r in rows))
        ans["full_credit"] = sum(r["grade"] == 1 for r in rows)
    return ans


def qa():
    path = ROOT / "qa/live"
    scope = read(path.parent / "scope.json")
    binding = read(path / "binding.json")
    check(
        binding == read(path.parent / "dry/approved.json")
        and all(
            sha(path.parent / f) == binding[k]
            for f, k in [("scope.json", "inputs"), ("run.py", "script"), ("catalog.json", "rates")]
        ),
        "preflight",
    )
    events = list(lines(path / "ledger.jsonl"))
    calls, cost = accounting(path, events)
    # Verify each resumed prefix independently, including the pre-request stop.
    ledger = (path / "ledger.jsonl").read_bytes().splitlines(keepends=True)
    for f in path.glob("continue-*.json"):
        meta = read(f)
        n = len(meta["completed"])
        pos = [i for i, e in enumerate(events) if e["event"] == "complete"][n - 1] + 1
        segment = events[:pos]
        paid = [e for e in segment if e["event"] == "settled"]
        check(
            [e["run"] for e in segment if e["event"] == "complete"] == meta["completed"]
            and hashlib.sha256(b"".join(ledger[:pos])).hexdigest() == meta["ledger"]
            and len(paid) == meta["receipt_count"]
            and paid[-1]["sum_cny"] == meta["settled"]
            and meta["runner"]
            in {sha(path.parent / file) for file in ["remaining1.py", "remaining.py"]},
            "continuation boundary",
        )
    runs = defaultdict(list)
    for e in events:
        runs[e["run"]].append(e)
    votes = table(path.parent / "score.csv")
    grading = {v["run"]: v for v in votes}
    graph_votes = table(path.parent / "cypher.csv")
    check(len(votes) == len(grading) == 72 and len(graph_votes) == 8, "review denominator")
    plan = [f"{arm}-{i}" for arm, ids in scope["groups"].items() for i in ids]
    check(len(plan) == len(runs) == 80 and list(runs) == plan, "execution order")
    groups = defaultdict(list)
    for name in plan:
        arm, number = name.split("-")
        case = scope["rows"][int(number) - 1]
        check(case["case"] == int(number), "question")
        data = read(path / (name + ".json"))
        row = dict(run=name, **timing(data, runs[name]))
        if arm == "cypher":
            vote = graph_votes[int(number) - 1]
            native = data["native"]
            check(
                vote["run"] == name
                and native["attempts"] == 1
                and row["components"] == ["text2cypher"],
                "graph call",
            )
            row.update(
                native=native["status"],
                routed=data["routed"],
                native_rows=len(native["rows"]),
                router=data["status"],
                method=data["method"],
                baseline=data["baseline"]["status"],
                native_hit=int(vote["native_hit"]),
                router_hit=int(vote["router_hit"]),
                template_hit=int(vote["template_hit"]),
            )
            for k, result in [
                ("native_hit", native),
                ("router_hit", data),
                ("template_hit", data["baseline"]),
            ]:
                check(row[k] in (0, 1) and (not row[k] or result["rows"]), "impossible graph hit")
        else:
            row.update(grade(data, case, grading[name]))
            if arm == "no_crag":
                check(row["crag"] == "off" and row["retrieval_calls"] <= 1, name)
            if arm == "no_query":
                check(
                    not row["rewrote"]
                    and "hyde" not in row["components"]
                    and all(
                        not q["understanding"]["intents"]
                        and not q["understanding"]["allow_hyde"]
                        and not q["understanding"]["step_back_query"]
                        for q in data["retrieval"]
                    ),
                    name,
                )
            if arm in {"no_self", "no_judge"}:
                check(
                    ("self_reflection" if arm == "no_self" else "independent_judge")
                    not in row["components"],
                    name,
                )
        groups[arm].append(row)
    check(sum(len(r["components"]) for group in groups.values() for r in group) == calls, "ledger")
    full = groups["full"]
    matched = [full[i - 1] for i in scope["groups"]["no_query"]]
    reports = {k: summary(v) for k, v in groups.items()}
    reports["matched"] = summary(matched)
    reports["cypher"]["outcomes"] = {
        k: dict(Counter(str(r[k]).lower() for r in groups["cypher"]))
        for k in ["native", "router", "baseline", "routed", "method"]
    }
    for k in ["native_hit", "router_hit", "template_hit", "native_rows"]:
        reports["cypher"][k] = sum(r[k] for r in groups["cypher"])
    for arm, rows in groups.items():
        if arm.startswith("no_"):
            check(scope["groups"][arm] == scope["groups"]["no_query"], "pairing")
            changes = [a["grade"] - b["grade"] for a, b in zip(rows, matched, strict=True)]
            reports[arm]["off_win_tie_loss"] = [
                sum((d > 0) - (d < 0) == s for d in changes) for s in (1, 0, -1)
            ]
    valid = [
        j
        for j, r in enumerate(matched)
        if r["success"]
        and all(rows[j]["success"] for k, rows in groups.items() if k.startswith("no_"))
    ]
    check(valid, "no complete pairs")
    paired = {
        k: summary([rows[j] for j in valid])
        for k, rows in {
            "matched": matched,
            **{k: v for k, v in groups.items() if k.startswith("no_")},
        }.items()
    }
    by = {
        k: {v: summary([r for r in full if r[k] == v]) for v in sorted(set(r[k] for r in full))}
        for k in ["kind", "confidence"]
    }
    return dict(
        calls=calls,
        cny=cost,
        groups=reports,
        complete_pairs=paired,
        **by,
        runs=sum(groups.values(), []),
    )


def report():
    check(
        sha(A6 / "prompt.md") == sha(ROOT / "e1/prompt.md")
        and read(A6 / "plan.json")["settings"] == read(ROOT / "e1/plan.json")["settings"],
        "E1 protocol",
    )
    check(
        sha(Path("config/retrieval-full.json")) == read(ROOT / "qa/live/binding.json")["profile"],
        "retrieval profile changed",
    )
    e1 = extraction(A6, "original") + extraction(ROOT / "e1", "added")
    check(len(set(r["paper"] for r in e1)) == 12, "duplicate paper")
    stats = summarize_e1(e1)
    model = qa()
    added = stats["added"]
    check(not any(added[k]["unknown_cost"] for k in ("PDF", "MD")), "unsettled")
    fee = sum(added[k]["micro_cny"] for k in ("PDF", "MD"))
    total = Decimal(model["cny"]) + Decimal(fee) / 1000000
    check(fee <= 2000000 and total <= 30 and model["calls"] + 12 <= 600, "budget")
    return dict(
        scope="NaCathode v1.4 AI-assisted exploratory run 1",
        human_review=0,
        estimated_cny=str(total),
        calls=model["calls"] + 12,
        extraction=stats,
        papers=e1,
        graph=graph(),
        qa=model,
    )


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, sort_keys=True, indent=2))
