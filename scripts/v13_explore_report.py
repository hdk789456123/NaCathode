"""Rebuild aggregate tables offline from the first responses, sealed references and AI diagnostics."""

import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from backend.infrastructure.eval.v13_stats import Result, Unit, compare, holm_primary
from scripts.score_v13_retrieval_dev import paper_score
from scripts.v13_explore_inputs import OUT, P3, ROOT, C, check, d, read, save
from scripts.v13_explore_qa import CAP, MODEL, digest, serial
from scripts.v13_explore_review import ARMS, REVIEW, parse, prompt, subjects

SEED = 20261224


def canonical(unit):
    if not isinstance(unit, str):
        return ""
    txt = re.sub(r"[\s·⋅*^{}]", "", unicodedata.normalize("NFKC", unit).lower().replace("−", "-"))
    return {
        "mahg-1": "mah/g",
        "ah/kg": "mah/g",
        "whkg-1": "wh/kg",
        "percent": "%",
        "percentage": "%",
    }.get(txt, txt)


def numeric(answer, ref):
    v = answer.get("value")
    return (
        type(v) in (int, float)
        and math.isfinite(v)
        and canonical(answer.get("unit")) == canonical(ref["unit"])
        and math.isclose(v, ref["value"], rel_tol=0.01, abs_tol=0.0)
    )


def passage_value(answer, ref):
    if ref["type"] == "unanswerable":
        return answer.get("value") is None
    v = answer.get("value")
    raw = re.split(r" by |, ", ref["answer"])[-1]
    val = float(raw.split()[0])
    count = len(raw.split()) == 1
    if type(v) not in (float, int):
        return False
    if count:
        return v == val
    if "10⁻" in raw and canonical(answer.get("unit")).startswith("cm"):
        val *= 10 ** int(unicodedata.normalize("NFKC", raw.split()[1])[2:].replace("−", "-"))
    return math.isclose(val, v, rel_tol=0.01)


def costs():
    pending = {}
    ids = set()
    keys = set()
    totals = {}
    peak = used = 0
    rates = {m: (a, b) for m, a, b in MODEL.values()}
    for r in d.rows(OUT / "paid.jsonl"):
        k = r["key"]
        if r["event"] == "reserve":
            check(k not in keys, "duplicate")
            keys.add(k)
            pending[k] = r
            peak = max(peak, used + sum(x["reserve"] for x in pending.values()))
            continue
        check(r["event"] == "settled" and k in pending and r["id"] not in ids, "unsettled")
        ids.add(r["id"])
        prior = pending.pop(k)
        a, b = rates[r["model"]]
        raw = read(OUT / "responses" / (k + ".json"))
        check(
            raw["key"] == k
            and raw["id"] == r["id"]
            and raw["model"] == prior["model"] == r["model"],
            "receipt",
        )
        check(
            raw["micro"] == r["micro"] == r["input"] * a + r["output"] * b <= prior["reserve"],
            "cost",
        )
        used += r["micro"]
        group = k.split("-")[-1] if not k.startswith("v11-dev") else "pilot"
        t = totals.setdefault(group, dict(count=0, input=0, output=0, micro=0, times=[]))
        t["count"] += 1
        for f in ("input", "output", "micro"):
            t[f] += r[f]
        t["times"].append(r["seconds"])
    check(not pending and 0 < used <= peak <= CAP, "ledger")
    check(keys == {p.stem for p in (OUT / "responses").glob("*.json")}, "receipts")
    for t in totals.values():
        t["seconds_p50_p95"] = np.percentile(t.pop("times"), [50, 95]).tolist()
    return dict(micro=used, peak_reserved=peak, requests=len(keys), groups=totals)


def case(x, arm, rec, src, ref):
    valid = rec["status"] == "success"
    judge = {}
    if valid:
        k = rec["key"] + "-review"
        report = read(REVIEW / (k + ".json"))
        check(report["sha"] == digest(serial(prompt(x, arm, rec, src)).encode()), "review input")
        check(report["result"] == parse(read(OUT / "responses" / (k + ".json"))), "review output")
        judge = report["result"] or {}
    pred = rec.get("answer", {})
    cited = pred.get("citations")
    cites = bool(
        isinstance(cited, list) and cited and all(type(i) is int and i in src for i in cited)
    )
    hit = valid and (numeric(pred, ref) if arm in ARMS else passage_value(pred, ref))
    ok = hit and judge.get("target", False)
    if x["kind"] == "unanswerable":
        ok = ok and judge.get("limitation", False) and judge.get("unsupported_number") is False
    support = bool(cites and judge.get("supported"))
    missing = valid and not judge
    if not valid:
        reason = "invalid"
    elif missing:
        reason = "review_unknown"
    elif ok:
        reason = "aligned" if support else "aligned_no_support"
    elif not src:
        reason = "no_context"
    elif x["kind"] == "unanswerable":
        reason = "missing_limitation_or_guess"
    elif not judge["available"]:
        reason = "insufficient_context"
    elif pred.get("value") is None:
        reason = "no_result"
    elif not hit:
        reason = "value_or_unit"
    else:
        reason = "target_or_condition"
    return dict(
        id=x["id"],
        paper=x["paper"],
        arm=arm,
        kind=x["kind"],
        valid=valid,
        graph=any("id" in r for r in src.values()),
        sources=len(src),
        bound=rec["bound"],
        hit=hit,
        review_missing=missing,
        score=None if missing and hit else int(ok),
        confidence=pred.get("confidence") or "unknown",
        answered=pred.get("value") is not None,
        supported=support,
        joint=bool(ok and support),
        cited=cites,
        reason=reason,
        unsupported_number=judge.get("unsupported_number"),
        limitation=judge.get("limitation"),
    )


def summary(rows):
    counts = {
        k: sum(bool(x[k]) for x in rows)
        for k in [
            "valid",
            "hit",
            "bound",
            "answered",
            "review_missing",
            "cited",
            "supported",
            "joint",
            "unsupported_number",
            "limitation",
            "graph",
        ]
    }
    counts.update(
        n=len(rows),
        correct=sum(x["score"] or 0 for x in rows),
        unknown=sum(x["score"] is None for x in rows),
        errors=Counter(x["reason"] for x in rows),
    )
    return counts


def paired(rows, a, b):
    group = [x for x in rows if x["arm"] in (a, b)]
    units = [Unit(x["id"], (x["paper"],)) for x in group if x["arm"] == a]
    check(len(units) == 88 and len(group) == 176, "paired")
    if any(x["score"] is None for x in group):
        return dict(arms=[a, b], missing=True)
    runs = {
        label: {x["id"]: Result(x["score"]) for x in group if x["arm"] == arm}
        for label, arm in [("Q6", a), ("Q4", b)]
    }
    report = compare("Q", units, runs, seed=SEED)
    report["arms"] = [a, b]
    report["paired"] = {
        k.replace("q6", "first").replace("q4", "second"): v for k, v in report["paired"].items()
    }
    return report


def run():
    for name, sha in read(P3 / "seal.json")["sha"].items():
        check(d.sha(C / name) == sha, "reference")
    refs = {
        r["question_id"]: r
        for r in d.rows(C / "numeric/numeric_candidates.jsonl")
        if r.get("status") == "candidate"
    }
    refs.update({r["qid"]: r for r in d.rows(C / "secondary/references.jsonl")})
    rows = []
    ranks = [[] for _ in range(7)]
    seconds = []
    for item, arm, rec, src in subjects():
        ref = refs[item["id"]]
        check(ref["paper_id"] == item["paper"], "paper")
        rows.append(case(item, arm, rec, src, ref))
        if arm == "Q2":
            e = read(OUT / "evidence" / (item["id"] + ".json"))
            seconds.append(e["seconds"])
            for stats, seq in zip(ranks, e["ranks"], strict=True):
                stats.append(
                    paper_score(
                        dict(ranked=seq, text_pages=[], sources=[], graph_evidence=[]),
                        item["paper"],
                    )
                )
    check(len(rows) == 451 and len({(x["id"], x["arm"]) for x in rows}) == 451, "cases")
    result = dict(
        cost=costs(),
        retrieval_p50_p95=np.percentile(seconds, [50, 95]).tolist(),
        ranking=[
            {k: mean(r[k] for r in stats) for k in ("recall5", "recall10", "mrr20", "ndcg5")}
            for stats in ranks
        ],
    )
    result["groups"] = {}
    for arm in ARMS:
        group = [x for x in rows if x["arm"] == arm]
        result["groups"][arm] = summary(group)
        for field in ("confidence", "kind", "graph"):
            result["groups"][arm][field + "_groups"] = {
                str(v): summary([x for x in group if x[field] == v])
                for v in sorted(set(x[field] for x in group))
            }
    result["passage"] = {
        t: summary([x for x in rows if x["kind"] == t])
        for t in ("comparison", "aggregation", "publication_lookup", "unanswerable")
    }
    result["pairs"] = [
        paired(rows, a, b) for a, b in [("Q6", "Q4"), ("Q5", "Q4"), ("Q6", "Q5"), ("Q6", "Q2")]
    ]
    e = read(ROOT / "outputs/eval/v1.3/stage7-preflight/dev-A-20261224-191158-529409/report.json")[
        "extraction"
    ]
    units = [Unit(p, (p,), r["references"]) for p, r in e["details"]["E1-PDF"].items()]
    result["E"] = compare(
        "E",
        units,
        {
            a: {p: Result(x["hits"], x["predictions"]) for p, x in group.items()}
            for a, group in e["details"].items()
        },
        seed=SEED,
    )
    check(math.isclose(result["E"]["difference"], e["difference"]), "E parity")
    result["G"] = {k: v for k, v in read(OUT / "G.json").items() if k != "details"}
    result["holm"] = holm_primary(
        dict(E=result["E"]["p"], G=result["G"]["p"], Q=result["pairs"][0].get("p"))
    )
    result["hashes"] = {
        f.name: d.sha(f)
        for f in (
            OUT / "paid.jsonl",
            OUT / "numeric-plan.json",
            REVIEW / "plan.json",
            Path(__file__),
        )
    }
    folder = OUT / ("score-" + digest(serial(result).encode())[:12])
    if folder.exists():
        check(
            read(folder / "report.json") == result and read(folder / "scores.json") == rows,
            "reproduction",
        )
    else:
        folder.mkdir()
        save(folder / "scores.json", rows)
        save(folder / "report.json", result)
    print(folder)
    print(result["cost"], result["pairs"][0], result["passage"])


if __name__ == "__main__":
    run()
