"""Offline v1.3 E1 file integration. No dataset discovery or default data paths."""

import json
from collections import defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path

from backend.infrastructure.eval import (
    v13_e1_diagnostics,
    v13_extraction_scoring,
    v13_scored_inputs,
    v13_stats,
)
from backend.infrastructure.ingestion.llm_extraction import schemas

_INPUTS = {"protocol": "protocol.json", "roster": "roster.json", "reference": "reference.jsonl"}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def _decode(raw):
    return json.loads(raw, object_pairs_hook=_unique)


def _snapshot(root):
    raw = {key: (root / name).read_bytes() for key, name in _INPUTS.items()}
    binding = {key: sha256(data).hexdigest() for key, data in raw.items()}
    code = sha256()
    for file in (
        __file__,
        v13_e1_diagnostics.__file__,
        v13_extraction_scoring.__file__,
        v13_scored_inputs.__file__,
        v13_stats.__file__,
        schemas.__file__,
    ):
        code.update(sha256(Path(file).read_bytes()).digest())
    binding["scorer"] = code.hexdigest()
    return raw, binding


def input_binding(root: Path):
    """Register independently before producing the two arms. Does not attest provenance."""
    return _snapshot(root)[1]


def _roster(rows):
    _require(isinstance(rows, list) and rows, "empty roster")
    units = {}
    for row in rows:
        p, source, n = row["paper_id"], row["source"], row["references"]
        _require(
            all(isinstance(k, str) and k and k == k.strip() for k in (p, source)),
            "invalid identity",
        )
        _require(p not in units and type(n) is int and n >= 0, "invalid roster")
        units[p] = v13_stats.Unit(p, (source,), n)
    _require(len({u.sources for u in units.values()}) == len(units), "duplicate source")
    return units


def _number(v):
    return type(v) in (float, int) and isfinite(v)


def _records(raw, units, fields, *, reference=False):
    """Assign every physical JSONL record by paper before checking its scoring fields."""
    valid = defaultdict(list)
    invalid = defaultdict(list)
    for line, data in enumerate(raw.splitlines(), 1):
        row = _decode(data)
        _require(isinstance(row, dict) and row.get("paper_id") in units, f"unassigned line {line}")
        p = row["paper_id"]
        material = row.get("material_mention")
        prop = row.get("property")
        value = row.get("value")
        unit = row.get("unit")
        nested = row.get("conditions", {})
        structured = isinstance(nested, dict)
        if not structured:
            nested = {}
        conditions = {k: row.get(k, nested.get(k)) for k in fields}
        consistent = all(k not in nested or k not in row or row[k] == nested[k] for k in fields)
        ok = (
            isinstance(material, str)
            and material.strip()
            and isinstance(prop, str)
            and prop in schemas.CANONICAL_UNITS
            and unit == schemas.CANONICAL_UNITS[prop]
            and _number(value)
            and structured
            and consistent
            and all(v is None or _number(v) for v in conditions.values())
            and row.get("cell_type") in (None, "unknown", "half", "full")
        )
        if not ok:
            _require(not reference, f"invalid reference line {line}")
            invalid[p].append(line)
            continue
        conditions["cell_type"] = row.get("cell_type") or "unknown"
        valid[p].append(
            v13_extraction_scoring.Record(
                str(line), material, prop, value, unit, conditions, paper_id=p
            )
        )
    return valid, invalid


def _score_files(root: Path, binding: dict, *, manifests: dict[str, str], single=False):
    names = ("E1-PDF",) if single else v13_stats.ARMS["E"]
    _require(set(manifests) == set(names), "unexpected extraction receipts")
    raw, actual = _snapshot(root)
    _require(binding == actual, "input digest mismatch")
    protocol = _decode(raw["protocol"])
    expected = dict(version="v1.3", dataset="synthetic", scope="full_paper", task="E")
    if single:
        _require(protocol.get("dataset") in ("synthetic", "B"), "unexpected validation pool")
        expected.update(dataset=protocol["dataset"], stage=3, scoring="known_fields_v1")
    _require(all(protocol.get(k) == v for k, v in expected.items()), "unexpected protocol")
    fields = protocol["condition_fields"]
    _require(
        isinstance(fields, list)
        and len(set(fields)) == len(fields)
        and fields
        and set(fields) <= set(schemas.CONDITION_FIELDS),
        "invalid condition fields",
    )
    groups = protocol.get("sample_groups", [])
    _require(isinstance(groups, list), "invalid sample groups")
    seed = protocol["seed"]
    _require(type(seed) is int and seed >= 0, "invalid seed")
    units = _roster(_decode(raw["roster"]))
    if single:
        _require(set(fields) == set(schemas.CONDITION_FIELDS), "need all six conditions")
        if expected["dataset"] == "B":
            _require(
                protocol.get("independent_reference") is True, "independent reference required"
            )
            _require(len(units) == 100, "expected 100 registered papers")
            _require(protocol.get("reference_reviewed") is True, "unreviewed reference")
            _require(protocol.get("candidate") == "r2_pdf_direct_v6", "wrong extraction candidate")
            _require(protocol.get("roster_binding") == _registered_digest(units), "unbound roster")
    aliases = defaultdict(list)
    for group in groups:
        _require(isinstance(group, dict) and group.get("paper_id") in units, "unknown alias paper")
        _require(isinstance(group.get("aliases"), list), "invalid aliases")
        aliases[group["paper_id"]].append(group)
    gold, _ = _records(raw["reference"], units, fields, reference=True)
    _require(
        all(len(gold[p]) == u.references for p, u in units.items()),
        "reference denominator mismatch",
    )
    arms = {}
    papers = {}
    artifacts = {}
    for arm in names:
        name = f"{arm}.json"
        meta = (root / name).read_bytes()
        artifacts[name] = sha256(meta).hexdigest()
        _require(artifacts[name] == manifests[arm], "manifest digest mismatch")
        doc = _decode(meta)
        _require(doc["arm"] == arm and doc["binding"] == actual, "run binding mismatch")
        name = f"{arm}.jsonl"
        predictions = (root / name).read_bytes()
        artifacts[name] = sha256(predictions).hexdigest()
        _require(artifacts[name] == doc["sha256"], "prediction digest mismatch")
        valid, invalid = _records(predictions, units, fields)
        items = []
        details = papers[arm] = {}
        for item in doc["items"]:
            p = item["paper_id"]
            _require(p in units and p not in details, "unknown or duplicate paper")
            status = item["status"]
            _require(status in ("success", "failed"), "unrun or unknown status")
            n = len(valid[p]) + len(invalid[p])
            _require(
                type(item["rows"]) is int and n == item["rows"], "prediction denominator mismatch"
            )
            _require(not (status == "failed" and n), "failed run contains rows")
            _require(
                not (status == "success" and item.get("error")), "conflicting execution status"
            )
            known = v13_e1_diagnostics.known_fields_score(
                gold[p], valid[p], paper_id=p, groups=aliases[p], invalid_count=len(invalid[p])
            )
            hits = known["hits"]
            details[p] = dict(
                status=status,
                tp=hits,
                fp=n - hits,
                fn=len(gold[p]) - hits,
                invalid_lines=invalid[p],
                known_fields=known,
                error=item.get("error"),
            )
            items.append(
                dict(key=p, status=status, hits=hits, predictions=n, error=item.get("error"))
            )
        _require(set(details) == set(units), "missing paper")
        _require(
            all(
                row["status"] != "failed"
                or (isinstance(row["error"], str) and row["error"].strip())
                for row in items
            ),
            "failed run requires a reason",
        )
        arms[arm] = dict(**expected, kind="scored_counts", arm=arm, binding=actual, items=items)
    if single:
        result = _single_report(papers["E1-PDF"], seed)
        result.update(**expected, binding=actual)
    else:
        result = v13_scored_inputs.compare_scored(
            "E", list(units.values()), arms, dataset=expected["dataset"], binding=actual, seed=seed
        )
    summary = {}
    for arm, records in papers.items():
        counts = [r["known_fields"] for r in records.values()]
        hits = sum(c["hits"] for c in counts)
        denominator = sum(c["references"] + c["predictions"] for c in counts)
        summary[arm] = dict(
            hits=hits,
            micro_f1=2 * hits / denominator if denominator else None,
            unjudged_fields=sum(len(c["unjudged_fields"]) for c in counts),
        )
    return dict(result, papers=papers, artifacts=artifacts, known_fields=summary)


def _registered_digest(units):
    return sha256(
        json.dumps(sorted((k, u.sources[0]) for k, u in units.items())).encode()
    ).hexdigest()


def _single_report(details, seed):
    import numpy as np

    counts = np.array(
        [[r["tp"], r["fp"], r["fn"]] for _, r in sorted(details.items())], dtype=np.int64
    )
    hits, fp, fn = map(int, counts.sum(axis=0))
    pred, refs = hits + fp, hits + fn
    rng = np.random.default_rng(seed)
    draws = []
    if len(counts) > 1:
        for _ in range(v13_stats.DRAWS // 100):
            picks = rng.integers(len(counts), size=(100, len(counts)))
            h, f, n = counts[picks].sum(axis=1).T
            den = 2 * h + f + n
            draws.extend((2 * h[den > 0] / den[den > 0]).tolist())
    return dict(
        papers_scored=len(details),
        references=refs,
        predictions=pred,
        hits=hits,
        precision=hits / pred if pred else None,
        recall=hits / refs if refs else None,
        micro_f1=2 * hits / (pred + refs) if pred + refs else None,
        failures=sum(r["status"] == "failed" for r in details.values()),
        seed=seed,
        valid_draws=len(draws),
        ci95=np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) == v13_stats.DRAWS else None,
    )


def score_files(root: Path, binding: dict, *, manifests: dict[str, str]):
    """Paired E1 synthetic rehearsal."""
    return _score_files(root, binding, manifests=manifests)


def score_stage3(root: Path, binding: dict, *, manifest: str, roster_digest=None):
    """Isolated PDF validation. Only the custodian can attest independent review."""
    protocol = _decode((root / "protocol.json").read_bytes())
    if protocol.get("dataset") == "B":
        _require(
            roster_digest and protocol.get("roster_binding") == roster_digest,
            "wrong frozen B roster",
        )
    return _score_files(root, binding, manifests={"E1-PDF": manifest}, single=True)
