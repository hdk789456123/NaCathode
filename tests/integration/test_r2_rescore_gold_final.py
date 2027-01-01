from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = PROJECT_ROOT / "outputs/eval/r2-rescore-20261219"


def _load_script(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.skipif(not ARCHIVE.exists(), reason="Requires the private R2 scoring archive")
def test_gold_views_row_counts(tmp_path: Path) -> None:
    script = _load_script("rescore_r2_gold_final")
    views = script.build_views(tmp_path)

    assert views["inclusive"]["n_rows"] == 616
    assert views["inclusive"]["n_test"] == 500
    assert views["inclusive"]["n_dev"] == 116
    assert views["exclusive"]["n_rows"] == 524
    assert views["exclusive"]["n_test"] == 422
    assert views["exclusive"]["n_dev"] == 102

    inclusive = _rows(tmp_path / "gold_views" / "inclusive" / "measurements.csv")
    exclusive = _rows(tmp_path / "gold_views" / "exclusive" / "measurements.csv")
    assert len(inclusive) == 616
    assert len(exclusive) == 524
    assert inclusive == _rows(script.GOLD_MEASUREMENTS)
    # Every exclusive row is an inclusive row; the view only drops ambiguity rows.
    assert [row for row in inclusive if row in exclusive] == exclusive
    assert views["exclusive"]["excluded_rows"] == 92
    assert views["inclusive"]["excluded_rows"] == 0


@pytest.mark.skipif(not ARCHIVE.exists(), reason="Requires the private R2 scoring archive")
def test_membership_indexes_match_measurements_and_provenance() -> None:
    script = _load_script("rescore_r2_gold_final")
    info = script.validate_gold_version()
    assert info["problems"] == []
    assert info["n_rows"] == 616
    assert len(info["frozen_indexes"]) == 92

    _fields, measurements = script._read_csv(script.GOLD_MEASUREMENTS)
    _mfields, membership = script._read_csv(script.MEMBERSHIP)
    provenance = script._read_jsonl(script.PROVENANCE)
    by_index = {record["data_record_index_1_based"]: record for record in provenance}

    frozen = [
        row for row in membership
        if (row.get("in_frozen_measurements") or "").strip() == "1"
    ]
    assert len(frozen) == 92
    for row in frozen:
        index = int(row["measurement_row_1_based"])
        record_id = row["record_id"]
        assert measurements[index - 1]["paper_id"] == record_id.split("-")[0]
        provenance_record = by_index[index]
        assert str(provenance_record["record_id"]).split("-")[0] == measurements[index - 1]["paper_id"]
        assert provenance_record["split"] == row["split"]
    assert sorted(int(row["measurement_row_1_based"]) for row in frozen) == info["frozen_indexes"]


@pytest.mark.skipif(not ARCHIVE.exists(), reason="Requires the private R2 scoring archive")
def test_archived_summary_and_manifest_are_consistent() -> None:
    manifest = json.loads((ARCHIVE / "rescore_manifest.json").read_text(encoding="utf-8"))
    assert manifest["gold_version"] == "r0-final-20261215-v1"
    assert manifest["flags"]["model_api_calls"] == 0
    assert manifest["flags"]["test_rerun"] is False
    assert manifest["flags"]["prompt_changed"] is False
    assert manifest["disclosure"].startswith("post-hoc gold-label rescore")
    for relpath, digest in manifest["inputs"].items():
        assert _sha(PROJECT_ROOT / relpath) == digest, relpath
    for relpath, digest in manifest["outputs"].items():
        assert _sha(PROJECT_ROOT / relpath) == digest, relpath
    for view in ("inclusive", "exclusive"):
        meta = json.loads((ARCHIVE / "gold_views" / view / "view_meta.json").read_text(encoding="utf-8"))
        assert meta["n_rows"] == manifest["gold_views"][view]["n_rows"]
        assert meta["files"]["measurements.csv"] == _sha(ARCHIVE / "gold_views" / view / "measurements.csv")
    summary = _rows(ARCHIVE / "rescore_summary.csv")
    assert len(summary) == 8
    by_key = {(row["group"], row["gold_scope"]): row for row in summary}
    assert by_key[("B", "inclusive")]["n_gold"] == "500"
    assert by_key[("B", "exclusive")]["n_gold"] == "422"
    assert by_key[("A", "inclusive")]["f1"] == "0.0"


@pytest.mark.skipif(not ARCHIVE.exists(), reason="Requires the private R2 scoring archive")
def test_rerun_reproduces_archived_outputs(tmp_path: Path) -> None:
    script = _load_script("rescore_r2_gold_final")
    manifest = json.loads((ARCHIVE / "rescore_manifest.json").read_text(encoding="utf-8"))
    script.run(tmp_path, write_ledger=False)
    for relpath in sorted(manifest["outputs"]):
        relative = Path(relpath).relative_to(ARCHIVE.relative_to(PROJECT_ROOT))
        produced = tmp_path / relative
        assert produced.exists(), relative
        assert _sha(produced) == manifest["outputs"][relpath], relpath


def test_script_has_no_network_or_model_client() -> None:
    source = (PROJECT_ROOT / "scripts" / "rescore_r2_gold_final.py").read_text(encoding="utf-8")
    for forbidden in ("import requests", "import httpx", "urllib.request", "openai", "socket"):
        assert forbidden not in source
