"""AI-R2-002: re-score the frozen 2026-12-12 R2 test predictions on the r0-final gold.

The March-style ablation in ``outputs/eval/r2`` was scored on the old test gold
(n=470).  This script re-scores the very same frozen prediction files on the two
reporting views of ``r0-final-20261215-v1`` without touching extraction, prompts,
matching or scoring semantics:

* ``inclusive`` — all 616 rows (test 500 / dev 116);
* ``exclusive`` — the 524 rows left after dropping the 92 rows listed in
  ``sensitivity_membership.csv`` with ``in_frozen_measurements == "1"``
  (test 422 / dev 102).

Zero model API, zero network, zero GPU.  The existing ``outputs/eval/r2`` files
and ``data/gold/**`` are read-only inputs and are never overwritten.

Usage:
    python scripts/rescore_r2_gold_final.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GOLD_VERSION = "r0-final-20261215-v1"
GOLD_VERSION_DIR = PROJECT_ROOT / "data/gold/versions" / GOLD_VERSION
GOLD_MEASUREMENTS = GOLD_VERSION_DIR / "measurements.csv"
GOLD_PAPERS = PROJECT_ROOT / "data/gold/papers.csv"
MEMBERSHIP = GOLD_VERSION_DIR / "sensitivity_membership.csv"
PROVENANCE = GOLD_VERSION_DIR / "measurement_provenance.jsonl"
OUT_DIR = PROJECT_ROOT / "outputs/eval/r2-rescore-20261219"
ABLATION = PROJECT_ROOT / "outputs/eval/r2/ablation.csv"
D_METRICS = PROJECT_ROOT / "outputs/eval/r2/D_regraded/metrics.json"
NUMBERS = PROJECT_ROOT / "outputs/thesis/numbers.csv"
NUMBERS_DETAIL = PROJECT_ROOT / "outputs/thesis/numbers_detail.csv"

GROUPS = (
    ("A", "regex baseline", "outputs/eval/regex_baseline/test/predictions.jsonl"),
    ("B", "LLM, body text only", "outputs/runs/20261212-114308_r2_test_B_text/predictions.jsonl"),
    ("C", "LLM + tables + captions", "outputs/runs/20261212-114912_r2_test_C_routed/predictions.jsonl"),
    ("D", "C + numeric grounding", "outputs/runs/20261212-114912_r2_test_C_routed_regraded/predictions_grounded.jsonl"),
)
SCOPES = ("inclusive", "exclusive")
LEDGER_SCOPE = {"inclusive": "all", "exclusive": "exclude_ambiguity"}
EXPECTED_VIEW_ROWS = {
    "inclusive": {"total": 616, "dev": 116, "test": 500},
    "exclusive": {"total": 524, "dev": 102, "test": 422},
}
EXPECTED_FROZEN_MEMBERSHIP = 92
SUMMARY_FIELDS = [
    "group", "gold_scope", "n_gold", "n_pred", "tp", "fp", "fn",
    "precision", "recall", "f1", "f1_ci_low", "f1_ci_high",
    "dedup_f1", "all_conditions_correct", "combined_hit_rate",
    "source_pred", "source_pred_sha256",
]
LEDGER_PREFIX = "r2_final_"
LEDGER_DATE = "2026-12-20"
LEDGER_COMMAND = "python scripts/rescore_r2_gold_final.py"
LEDGER_SOURCE = "outputs/eval/r2-rescore-20261219/rescore_summary.csv"
LEDGER_USED_IN = "3.6 实验（消融，r0-final 双口径重评）；AI辅助审核+AI-R2-002；quality_certified=false；post-hoc rescore, not a test rerun"
LEDGER_STATUS = "posthoc-gold-rescore-not-certified"
DISCLOSURE = "post-hoc gold-label rescore on frozen 2026-12-12 predictions; not a test rerun"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _paper_splits() -> dict[str, str]:
    _, rows = _read_csv(GOLD_PAPERS)
    return {row["paper_id"]: row["split"] for row in rows}


def validate_gold_version() -> dict[str, object]:
    """Check r0-final measurements against the membership and provenance indexes."""
    _, measurements = _read_csv(GOLD_MEASUREMENTS)
    _, membership = _read_csv(MEMBERSHIP)
    provenance = _read_jsonl(PROVENANCE)
    splits = _paper_splits()
    problems: list[str] = []
    frozen: set[int] = set()

    for row in membership:
        flag = (row.get("in_frozen_measurements") or "").strip()
        raw_index = (row.get("measurement_row_1_based") or "").strip()
        record_id = row.get("record_id") or ""
        if flag == "1":
            if not raw_index:
                problems.append(f"frozen membership row without index: {record_id}")
                continue
            index = int(raw_index)
            if not 1 <= index <= len(measurements):
                problems.append(f"frozen membership index out of range: {record_id} -> {index}")
                continue
            paper_id = record_id.split("-")[0]
            if measurements[index - 1]["paper_id"] != paper_id:
                problems.append(f"membership index {index} points to {measurements[index - 1]['paper_id']}, not {paper_id}")
                continue
            if splits.get(paper_id) != row.get("split"):
                problems.append(f"membership split mismatch for {record_id}: {row.get('split')} vs {splits.get(paper_id)}")
            if index in frozen:
                problems.append(f"membership index listed twice: {index}")
            frozen.add(index)
        elif raw_index:
            problems.append(f"non-frozen membership row carries an index: {record_id}")

    prov_by_index: dict[int, dict[str, object]] = {}
    for record in provenance:
        index = record.get("data_record_index_1_based")
        if not isinstance(index, int) or not 1 <= index <= len(measurements):
            problems.append(f"provenance index invalid: {record.get('record_id')} -> {index!r}")
            continue
        if index in prov_by_index:
            problems.append(f"provenance index listed twice: {index}")
        prov_by_index[index] = record
        if measurements[index - 1]["paper_id"] != str(record.get("record_id", "")).split("-")[0]:
            problems.append(f"provenance index {index} paper mismatch")
        if record.get("split") != splits.get(measurements[index - 1]["paper_id"]):
            problems.append(f"provenance split mismatch at index {index}")

    if len(provenance) != len(measurements):
        problems.append(f"provenance rows {len(provenance)} != measurements rows {len(measurements)}")
    if set(prov_by_index) != set(range(1, len(measurements) + 1)):
        problems.append("provenance does not cover every measurement row exactly once")
    if len({str(r.get("record_id")) for r in provenance}) != len(provenance):
        problems.append("provenance record_id values are not unique")

    return {
        "n_rows": len(measurements),
        "frozen_indexes": sorted(frozen),
        "membership_rows": len(membership),
        "provenance_rows": len(provenance),
        "problems": problems,
    }


def build_views(out_dir: Path) -> dict[str, dict[str, object]]:
    """Write the inclusive and exclusive gold views (measurements.csv + papers.csv)."""
    info = validate_gold_version()
    if info["problems"]:
        raise ValueError("r0-final gold validation failed: " + "; ".join(info["problems"]))  # type: ignore[arg-type]
    frozen = set(info["frozen_indexes"])  # type: ignore[arg-type]
    if len(frozen) != EXPECTED_FROZEN_MEMBERSHIP:
        raise ValueError(f"expected {EXPECTED_FROZEN_MEMBERSHIP} frozen membership rows, found {len(frozen)}")

    fieldnames, measurements = _read_csv(GOLD_MEASUREMENTS)
    splits = _paper_splits()
    views: dict[str, dict[str, object]] = {}
    for scope in SCOPES:
        view_dir = out_dir / "gold_views" / scope
        view_dir.mkdir(parents=True, exist_ok=True)
        if scope == "inclusive":
            shutil.copyfile(GOLD_MEASUREMENTS, view_dir / "measurements.csv")
            rows = measurements
        else:
            rows = [row for index, row in enumerate(measurements, 1) if index not in frozen]
            with (view_dir / "measurements.csv").open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        shutil.copyfile(GOLD_PAPERS, view_dir / "papers.csv")

        split_counts = Counter(splits.get(row["paper_id"], "unknown") for row in rows)
        counts = {"total": len(rows), "dev": split_counts.get("dev", 0), "test": split_counts.get("test", 0)}
        if counts != EXPECTED_VIEW_ROWS[scope]:
            raise ValueError(f"view {scope} row counts {counts} != {EXPECTED_VIEW_ROWS[scope]}")
        meta: dict[str, object] = {
            "scope": scope,
            "gold_version": GOLD_VERSION,
            "n_rows": counts["total"],
            "n_dev": counts["dev"],
            "n_test": counts["test"],
            "n_papers": len({row["paper_id"] for row in rows}),
            "excluded_rows": 0 if scope == "inclusive" else len(frozen),
            "source": {
                rel(GOLD_MEASUREMENTS): sha256_file(GOLD_MEASUREMENTS),
                rel(GOLD_PAPERS): sha256_file(GOLD_PAPERS),
                rel(MEMBERSHIP): sha256_file(MEMBERSHIP),
            },
            "files": {
                "measurements.csv": sha256_file(view_dir / "measurements.csv"),
                "papers.csv": sha256_file(view_dir / "papers.csv"),
            },
        }
        (view_dir / "view_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        views[scope] = meta
    return views


def _write_error_categories(out_dir: Path) -> int:
    errors_path = out_dir / "errors.csv"
    if not errors_path.exists():
        return 0
    _, rows = _read_csv(errors_path)
    counts = Counter(row["category"] for row in rows)
    total = sum(counts.values())
    with (out_dir / "error_categories.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "count", "share"])
        for category, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            writer.writerow([category, count, round(count / total, 4)])
    return total


def _evaluate(pred_rel: str, gold_dir_rel: str, out_rel: str) -> list[str]:
    command = [
        "python", "scripts/eval_extraction.py",
        "--pred", pred_rel,
        "--gold-dir", gold_dir_rel,
        "--split", "test",
        "--out-dir", out_rel,
        "--bootstrap", "1000",
        "--dedup-projection", "both",
        "--combined", "exclude",
    ]
    resolved = [sys.executable, *command[1:]]
    subprocess.run(resolved, cwd=PROJECT_ROOT, check=True, capture_output=True, text=True)
    return command


def _summary_row(group: str, scope: str, metrics_path: Path, pred_rel: str) -> dict[str, object]:
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    strict = report["strict"]
    micro = strict["micro"]
    ci = strict.get("bootstrap_95ci") or {}
    dedup_micro = ((report.get("dedup") or {}).get("strict") or {}).get("micro", {})
    conditions = strict.get("conditions") or {}
    combined = report.get("combined") or {}
    return {
        "group": group,
        "gold_scope": scope,
        "n_gold": report.get("n_gold"),
        "n_pred": report.get("n_pred"),
        "tp": micro.get("tp"),
        "fp": micro.get("fp"),
        "fn": micro.get("fn"),
        "precision": micro.get("precision"),
        "recall": micro.get("recall"),
        "f1": micro.get("f1"),
        "f1_ci_low": ci.get("f1_ci_low"),
        "f1_ci_high": ci.get("f1_ci_high"),
        "dedup_f1": dedup_micro.get("f1"),
        "all_conditions_correct": conditions.get("all_conditions_correct"),
        "combined_hit_rate": combined.get("hit_rate"),
        "source_pred": pred_rel,
        "source_pred_sha256": sha256_file(PROJECT_ROOT / pred_rel),
    }


def _fmt(value: object) -> str:
    if value is None:
        return ""
    return str(value)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _fmt(row.get(key)) for key in fieldnames})


def _delta(a: object, b: object) -> str:
    if a is None or b is None:
        return ""
    return f"{round(float(a) - float(b), 4):.4f}"


def write_vs_old(summary_rows: list[dict[str, object]], path: Path) -> None:
    _, old_rows = _read_csv(ABLATION)
    old_by_group = {row["group"]: row for row in old_rows}
    by_key = {(str(row["group"]), str(row["gold_scope"])): row for row in summary_rows}
    fieldnames = ["group"]
    for prefix in ("old", "inclusive", "exclusive"):
        for name in (
            "n_gold", "precision", "recall", "f1", "f1_ci_low", "f1_ci_high",
            "dedup_f1", "all_conditions_correct", "combined_hit_rate",
        ):
            fieldnames.append(f"{prefix}_{name}")
    fieldnames += ["delta_f1_inclusive_minus_old", "delta_f1_exclusive_minus_old"]
    rows: list[dict[str, object]] = []
    for group, _description, _pred in GROUPS:
        old = old_by_group.get(group, {})
        inc = by_key.get((group, "inclusive"), {})
        exc = by_key.get((group, "exclusive"), {})
        row: dict[str, object] = {"group": group}
        for name in ("n_gold", "precision", "recall", "f1", "f1_ci_low", "f1_ci_high", "dedup_f1", "all_conditions_correct", "combined_hit_rate"):
            row[f"old_{name}"] = old.get(name, "")
        for prefix, src in (("inclusive", inc), ("exclusive", exc)):
            for name in ("n_gold", "precision", "recall", "f1", "f1_ci_low", "f1_ci_high", "dedup_f1", "all_conditions_correct", "combined_hit_rate"):
                row[f"{prefix}_{name}"] = src.get(name)
        row["delta_f1_inclusive_minus_old"] = _delta(inc.get("f1"), old.get("f1"))
        row["delta_f1_exclusive_minus_old"] = _delta(exc.get("f1"), old.get("f1"))
        rows.append(row)
    _write_csv(path, fieldnames, rows)


def _ci_text(low: object, high: object) -> str:
    if low is None or high is None:
        return ""
    parts = []
    for value in (float(low), float(high)):
        text = f"{value:.3f}"
        if text.endswith("0"):
            stripped = text.rstrip("0")
            if not stripped.endswith("."):
                text = stripped
        parts.append(text)
    return "-".join(parts)


def ledger_rows(summary_rows: list[dict[str, object]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    by_key = {(str(row["group"]), str(row["gold_scope"])): row for row in summary_rows}
    for group, _description, _pred in GROUPS:
        for scope in SCOPES:
            src = by_key[(group, scope)]
            base = f"{LEDGER_PREFIX}{group}_{LEDGER_SCOPE[scope]}"
            values = {
                "precision": _fmt(src.get("precision")),
                "recall": _fmt(src.get("recall")),
                "f1": _fmt(src.get("f1")),
                "f1_ci": _ci_text(src.get("f1_ci_low"), src.get("f1_ci_high")),
                "dedup_f1": _fmt(src.get("dedup_f1")),
                "all_conditions_correct": _fmt(src.get("all_conditions_correct")),
                "combined_hit_rate": _fmt(src.get("combined_hit_rate")),
            }
            for name, value in values.items():
                rows.append({
                    "metric": f"{base}_{name}",
                    "value": value,
                    "unit": "ratio",
                    "source_command": LEDGER_COMMAND,
                    "source_file": LEDGER_SOURCE,
                    "date": LEDGER_DATE,
                    "used_in": LEDGER_USED_IN,
                    "status": LEDGER_STATUS,
                })
    return rows


def _upsert_ledger(path: Path, rows: list[dict[str, str]]) -> tuple[int, int]:
    """Drop earlier rows with the r2_final_ prefix and append the fresh block."""
    raw = path.read_text(encoding="utf-8-sig").splitlines()
    header = next(csv.reader([raw[0]]))
    if header != ["metric", "value", "unit", "source_command", "source_file", "date", "used_in", "status"]:
        raise ValueError(f"unexpected ledger header in {path}: {header}")
    kept = [line for line in raw[1:] if line and not line.startswith(LEDGER_PREFIX)]
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=header, lineterminator="\n")
    for row in rows:
        writer.writerow(row)
    added = buffer.getvalue().splitlines()
    path.write_text("\n".join([raw[0], *kept, *added]) + "\n", encoding="utf-8-sig")
    return len(kept), len(added)


def _collect_outputs(out_dir: Path, exclude: set[Path]) -> dict[str, str]:
    files = sorted(
        path for path in out_dir.rglob("*")
        if path.is_file() and path not in exclude
    )
    return {rel(path): sha256_file(path) for path in files}


def _d_discrepancy_note() -> str:
    _, old_rows = _read_csv(ABLATION)
    old_d = next((row for row in old_rows if row["group"] == "D"), {})
    d_metrics = json.loads(D_METRICS.read_text(encoding="utf-8"))
    micro = d_metrics["strict"]["micro"]
    return (
        "旧 outputs/eval/r2/ablation.csv 的 D 行记为 "
        f"precision={old_d.get('precision')}, recall={old_d.get('recall')}, f1={old_d.get('f1')}"
        "（与 numbers.csv 的 r2_test_D_* 一致），而 outputs/eval/r2/D_regraded/metrics.json 的 "
        f"strict.micro 为 precision={micro.get('precision')}, recall={micro.get('recall')}, f1={micro.get('f1')}；"
        "二者第 4 位小数不一致，本脚本不修改旧文件，重评数字以本目录为准。"
    )


def run(out_dir: Path = OUT_DIR, *, write_ledger: bool = True) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    views = build_views(out_dir)

    eval_commands: list[str] = []
    summary_rows: list[dict[str, object]] = []
    error_totals: dict[str, int] = {}
    for scope in SCOPES:
        gold_dir_rel = rel(out_dir / "gold_views" / scope)
        for group, _description, pred_rel in GROUPS:
            group_out = out_dir / scope / group
            group_out_rel = rel(group_out)
            command = _evaluate(pred_rel, gold_dir_rel, group_out_rel)
            eval_commands.append(" ".join(command))
            total = _write_error_categories(group_out)
            error_totals[f"{scope}/{group}"] = total
            summary_rows.append(_summary_row(group, scope, group_out / "metrics.json", pred_rel))

    summary_path = out_dir / "rescore_summary.csv"
    _write_csv(summary_path, SUMMARY_FIELDS, summary_rows)
    vs_old_path = out_dir / "rescore_vs_old.csv"
    write_vs_old(summary_rows, vs_old_path)

    if write_ledger:
        rows = ledger_rows(summary_rows)
        _upsert_ledger(NUMBERS, rows)
        _upsert_ledger(NUMBERS_DETAIL, rows)

    inputs = [GOLD_MEASUREMENTS, GOLD_PAPERS, MEMBERSHIP, PROVENANCE, ABLATION, D_METRICS]
    inputs += [PROJECT_ROOT / pred_rel for _group, _description, pred_rel in GROUPS]
    manifest_path = out_dir / "rescore_manifest.json"
    manifest = {
        "batch": "AI-R2-002",
        "gold_version": GOLD_VERSION,
        "date": LEDGER_DATE,
        "flags": {
            "model_api_calls": 0,
            "network_calls": 0,
            "gpu": 0,
            "test_rerun": False,
            "prompt_changed": False,
            "scoring_changed": False,
        },
        "disclosure": DISCLOSURE,
        "inputs": {rel(path): sha256_file(path) for path in inputs},
        "gold_views": views,
        "commands": eval_commands,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "machine": platform.machine(),
        },
        "error_totals": error_totals,
        "notes": [
            _d_discrepancy_note(),
            "r0-final 616 行（test 500 / dev 116）；排除歧义口径剔除 sensitivity_membership.csv 中 in_frozen_measurements=='1' 的 92 行后 524 行（test 422 / dev 102）。",
            "A–D 为 2026-12-12 冻结预测文件，本次未重跑任何模型调用；bootstrap 1000 次按论文重采样（seed 由 metrics.py 固定为 42）。",
        ],
        "outputs": _collect_outputs(out_dir, {manifest_path}),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"summary_rows": summary_rows, "manifest": manifest}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--no-ledger", action="store_true", help="skip numbers.csv / numbers_detail.csv append")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    result = run(out_dir, write_ledger=not args.no_ledger)
    for row in result["summary_rows"]:
        print(
            f"{row['gold_scope']:9s} {row['group']} n_gold={row['n_gold']} F1={row['f1']} "
            f"CI=({row['f1_ci_low']}-{row['f1_ci_high']}) P={row['precision']} R={row['recall']} "
            f"dedup_f1={row['dedup_f1']} cond={row['all_conditions_correct']} combined={row['combined_hit_rate']}"
        )
    print(f"-> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
