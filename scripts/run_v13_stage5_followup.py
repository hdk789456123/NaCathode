"""Offline Stage 5 follow-up from the frozen A-pool development records.

Run with python -B -m scripts.run_v13_stage5_followup. This never trains or
registers a production model and does not read B/C questions or labels.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from backend.infrastructure.eval.dev_v13 import ROOT, sha
from backend.infrastructure.ml.train import fit_quantile_models
from scripts.run_v13_prediction_dev import SEED, evaluate, training_inputs

SOURCE = ROOT / "outputs/eval/v1.3/G5-G7/dev-A-20261224-010355-574105"
OUTPUT = ROOT / "outputs/stage5-v6/retention-followup"


def eligible_rows(rows: list[dict]) -> tuple[list[dict], list[str]]:
    selected, excluded = [], []
    for row in rows:
        cycles = row["after"].get("cycle_number")
        if type(cycles) in (int, float) and cycles > 0 and float(cycles).is_integer():
            selected.append(row)
        else:
            excluded.append(row["id"])
    return selected, excluded


def intervals(data: list[dict], axis: str) -> dict:
    """Fit each fold's element vocabulary and numeric medians on training rows."""
    groups = np.array([row[axis] for row in data])
    papers = np.array([row["paper"] for row in data])
    y = np.array([row["y"] for row in data], dtype=float)
    ledger: list[dict | None] = [None] * len(data)
    folds = []
    for fold, (train, test) in enumerate(GroupKFold(5).split(y, y, groups)):
        assert not set(groups[train]) & set(groups[test])
        features = training_inputs(data, train)
        values, columns = features["after"]["joint"]
        X = pd.DataFrame(values, columns=columns)
        bundle = fit_quantile_models(
            X.iloc[train], pd.Series(y[train], index=X.iloc[train].index), seed=SEED
        )
        held = X.iloc[test].fillna(bundle["medians"]).fillna(0.0)
        pred = {name: model.predict(held) for name, model in bundle["models"].items()}
        folds.append(
            {
                "fold": fold,
                "train_rows": len(train),
                "test_rows": len(test),
                "train_papers": len(set(papers[train])),
                "test_papers": len(set(papers[test])),
                "feature_count": len(columns),
            }
        )
        for j, i in enumerate(test):
            p10, p50, p90 = (float(pred[k][j]) for k in ("p10", "p50", "p90"))
            low, high = min(p10, p50, p90), max(p10, p50, p90)
            ledger[i] = {
                "id": data[i]["id"],
                "paper": data[i]["paper"],
                "fold": fold,
                "target": float(y[i]),
                "p10": p10,
                "p50": p50,
                "p90": p90,
                "low": low,
                "high": high,
                "raw_covered": bool(p10 <= y[i] <= p90),
                "covered": bool(low <= y[i] <= high),
                "raw_crossed": bool(p10 > p90),
            }
    assert all(row is not None for row in ledger)
    assert [row["id"] for row in ledger] == [row["id"] for row in data]
    widths = np.array([row["high"] - row["low"] for row in ledger])
    covered = np.array([row["covered"] for row in ledger])
    by_paper = {paper: float(np.mean(covered[papers == paper])) for paper in set(papers)}
    return {
        "axis": axis,
        "nominal_coverage": 0.8,
        "interpretation": "uncalibrated out-of-fold quantile bounds on PDF-extracted labels",
        "rows": len(data),
        "papers": len(by_paper),
        "coverage": float(np.mean(covered)),
        "paper_balanced_coverage": float(np.mean(list(by_paper.values()))),
        "raw_coverage": float(np.mean([row["raw_covered"] for row in ledger])),
        "raw_crossed": sum(row["raw_crossed"] for row in ledger),
        "mean_width_percentage_points": float(np.mean(widths)),
        "median_width_percentage_points": float(np.median(widths)),
        "folds": folds,
        "predictions": ledger,
    }


def main() -> None:
    if (
        sha(SOURCE / "sha256.json")
        != "3218e1a7c725e6c2b56c0c132b1dd0b6f6d4499d5d32d7cc95c0e22f22464dc0"
    ):
        raise ValueError("unrecognized A-pool snapshot")
    checksums = json.loads((SOURCE / "sha256.json").read_text())
    mismatches = [name for name, expected in checksums.items() if sha(SOURCE / name) != expected]
    if mismatches:
        raise ValueError(f"frozen A-pool files changed: {mismatches}")
    rows = json.loads((SOURCE / "capacity_retention.json").read_text())
    data, excluded = eligible_rows(rows)
    if len(data) < 5 or len({row["paper"] for row in data}) < 5:
        raise ValueError("too few eligible A-pool retention rows")
    now = datetime.now().astimezone()
    out = OUTPUT / now.strftime("dev-A-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    protocol = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": sha(SOURCE / "capacity_retention.json"),
        "source_manifest_sha256": sha(SOURCE / "sha256.json"),
        "script_sha256": sha(Path(__file__)),
        "dependencies": {
            name: sha(ROOT / name)
            for name in (
                "scripts/run_v13_prediction_dev.py",
                "backend/infrastructure/ml/train.py",
                "backend/infrastructure/eval/dev_v13.py",
                "backend/infrastructure/ml/explain.py",
            )
        },
        "bounds": "min and max over all three quantiles, matching PropertyPredictor",
        "started": now.isoformat(),
        "scope": "A only, PDF-extracted retention labels, exploratory",
        "seed": SEED,
        "folds": 5,
        "axes": ["paper", "composition"],
        "cycles_required": True,
        "external_calls": 0,
        "registered_model": False,
    }
    report = {
        "source_rows": len(rows),
        "eligible_rows": len(data),
        "excluded_missing_cycles": excluded,
        "papers": len({row["paper"] for row in data}),
        "composition_groups": len({row["composition"] for row in data}),
        "target_unit": "percent",
        "prediction_error_unit": "percentage points",
        "label_source": "model-extracted PDF measurements, not independent ground truth",
    }
    for axis in protocol["axes"]:
        model_report, predictions = evaluate(data, axis)
        interval_report = intervals(data, axis)
        for point, interval in zip(predictions, interval_report["predictions"], strict=True):
            if (point["id"], point["fold"]) != (interval["id"], interval["fold"]):
                raise ValueError("inconsistent prediction and interval folds")
        secondary = "composition" if axis == "paper" else "paper"
        report[axis] = {
            "models": model_report,
            "intervals": {k: v for k, v in interval_report.items() if k != "predictions"},
            "secondary_axis": secondary,
            "secondary_overlap_rows": sum(row["other_axis_seen"] for row in predictions),
        }
        (out / f"{axis}.json").write_text(
            json.dumps(
                {"models": predictions, "intervals": interval_report["predictions"]},
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
        )
    for name, obj in (("protocol.json", protocol), ("report.json", report)):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))
    (out / "sha256.json").write_text(
        json.dumps(
            {p.name: sha(p) for p in sorted(out.glob("*.json")) if p.name != "sha256.json"},
            indent=2,
        )
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("source_rows", "eligible_rows", "papers", "composition_groups")
            },
            ensure_ascii=False,
        )
    )
    for axis in protocol["axes"]:
        print(axis, report[axis]["models"]["metrics"]["rf"], report[axis]["intervals"]["coverage"])


if __name__ == "__main__":
    main()
