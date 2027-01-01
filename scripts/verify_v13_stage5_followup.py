"""Read-only arithmetic and provenance check of the two Stage 5 follow-ups."""

import json
import math
from collections import defaultdict

from backend.infrastructure.eval.dev_v13 import ROOT, sha

STAGE = ROOT / "outputs/stage5-v6"


def read(path):
    return json.loads(path.read_bytes())


def check_run(directory, target_file, unit, point_source):
    checksums = read(directory / "sha256.json")
    assert all(sha(directory / name) == digest for name, digest in checksums.items())
    protocol = read(directory / "protocol.json")
    assert protocol["external_calls"] == 0
    source = ROOT / protocol["source"]
    assert sha(source / target_file) == (
        protocol["source_sha256"]
        if "source_sha256" in protocol
        else protocol["inputs"][target_file]
    )
    data = read(source / target_file)
    report = read(directory / "report.json")
    for axis in ("paper", "composition"):
        rows = read(directory / f"{axis}.json")
        rows = rows["intervals"] if isinstance(rows, dict) else rows
        assert len(rows) == len({r["id"] for r in rows})
        by_id = {r["id"]: r for r in data}
        folds = defaultdict(list)
        for r in rows:
            assert r["id"] in by_id
            assert r["target"] == by_id[r["id"]]["y"]
            folds[r["fold"]].append(r)
            assert math.isclose(r["low"], min(r["p10"], r["p50"], r["p90"]))
            assert math.isclose(r["high"], max(r["p10"], r["p50"], r["p90"]))
            assert r["covered"] == (r["low"] <= r["target"] <= r["high"])
            assert r["raw_covered"] == (r["p10"] <= r["target"] <= r["p90"])
        assert len(folds) == 5
        selected_ids = {r["id"] for r in rows}
        assert selected_ids == {
            d["id"] for d in data if unit != "%" or d["after"]["cycle_number"] is not None
        }
        if unit == "%":
            points = read(directory / f"{axis}.json")["models"]
            for point, row in zip(points, rows, strict=True):
                assert (point["id"], point["fold"]) == (row["id"], row["fold"])
                assert math.isclose(
                    point["shap_base"] + sum(point["shap"].values()),
                    point["pred"]["rf"],
                    abs_tol=1e-6,
                )
            targets = [r["target"] for r in rows]
            mean = sum(targets) / len(targets)
            for name, stats in report[axis]["models"]["metrics"].items():
                errors = [abs(p["pred"][name] - t) for p, t in zip(points, targets, strict=True)]
                sse = sum(e**2 for e in errors)
                assert math.isclose(stats["mae"], sum(errors) / len(errors))
                assert math.isclose(stats["rmse"], math.sqrt(sse / len(errors)))
                assert math.isclose(stats["r2"], 1 - sse / sum((v - mean) ** 2 for v in targets))
        for fold, group in folds.items():
            held = {by_id[r["id"]][axis] for r in group}
            trained = {
                d[axis]
                for d in data
                if d["id"] in selected_ids and d["id"] not in {r["id"] for r in group}
            }
            assert held.isdisjoint(trained)
            assert all(r["fold"] == fold for r in group)
        summary = report[axis]["intervals"] if "intervals" in report[axis] else report[axis]
        assert math.isclose(summary["coverage"], sum(r["covered"] for r in rows) / len(rows))
        assert math.isclose(
            summary["raw_coverage"], sum(r["raw_covered"] for r in rows) / len(rows)
        )
        key = "mean_width_percentage_points" if unit == "%" else "mean_width_mAh_g"
        assert math.isclose(summary[key], sum(r["high"] - r["low"] for r in rows) / len(rows))
        assert summary["raw_crossed"] == sum(r["raw_crossed"] for r in rows)
        if point_source:
            original = read(point_source / f"{axis}.json")
            assert [(r["id"], r["fold"]) for r in original] == [(r["id"], r["fold"]) for r in rows]
        print(directory.name, axis, len(rows), summary["coverage"])


def main():
    retention = sorted((STAGE / "retention-followup").glob("dev-A-*"))[-1]
    capacity = sorted((STAGE / "capacity-intervals").glob("dev-A-*"))[-1]
    source = ROOT / "outputs/eval/v1.3/G5-G7/dev-A-20261224-010355-574105"
    check_run(retention, "capacity_retention.json", "%", None)
    check_run(capacity, "specific_capacity.json", "mAh/g", source)
    print("Stage 5 follow-up digests, disjoint folds and interval arithmetic verified")


if __name__ == "__main__":
    main()
