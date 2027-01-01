"""Offline candidate export with pinned inputs and source audit."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def cpu_environment(env: dict | None = None) -> dict[str, str]:
    """API extraction and sklearn/data preparation need no local deep-learning runtime."""
    return dict(
        os.environ if env is None else env,
        USE_TORCH="0",
        USE_TF="0",
        USE_FLAX="0",
        CUDA_VISIBLE_DEVICES="",
        MPLBACKEND="Agg",
    )


def strict_object(text: str) -> dict:
    """Reject duplicate keys and non-finite provenance metadata."""

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"non-finite JSON constant: {value}")

    value = json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("provenance metadata must be a JSON object")
    return value


def preflight_lora_snapshot(
    path: Path, model: str | None = None, prompt_version: str | None = None
) -> dict:
    """Pin the replay source before any output or subprocess is created."""
    path = path if path.is_absolute() else PROJECT_ROOT / path
    path = path.resolve(strict=True)
    data = path.read_bytes()
    rows = [strict_object(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("LoRA input snapshot must contain at least one paper")
    paper_ids, teachers = set(), set()
    for row in rows:
        paper_id = row.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id.strip() or paper_id in paper_ids:
            raise ValueError("snapshot paper IDs must be nonempty and unique")
        paper_ids.add(paper_id)
        config = row.get("replay_config")
        if not isinstance(config, dict):
            raise ValueError(f"{paper_id}: snapshot must contain replay_config")
        pair = config.get("model"), config.get("prompt_version")
        if any(not isinstance(value, str) or not value.strip() for value in pair):
            raise ValueError(f"{paper_id}: snapshot model/prompt must be nonempty strings")
        if type(config.get("batch_char_budget")) is not int or config["batch_char_budget"] <= 0:
            raise ValueError(f"{paper_id}: snapshot batch_char_budget must be a positive integer")
        modalities = config.get("modalities")
        if (
            not isinstance(modalities, list)
            or not modalities
            or any(
                not isinstance(value, str) or value not in {"caption", "table", "text"}
                for value in modalities
            )
            or len(set(modalities)) != len(modalities)
        ):
            raise ValueError(
                f"{paper_id}: snapshot modalities must be a nonempty unique supported list"
            )
        teachers.add(pair)
    if len(teachers) != 1:
        raise ValueError("snapshot must use one homogeneous model/prompt pair")
    teacher_model, teacher_prompt = teachers.pop()
    if model is not None and model != teacher_model:
        raise ValueError("--lora-model differs from the input snapshot")
    if prompt_version is not None and prompt_version != teacher_prompt:
        raise ValueError("--lora-prompt-version differs from the input snapshot")
    return {
        "input_snapshot": str(path),
        "input_snapshot_sha256": hashlib.sha256(data).hexdigest(),
        "model": teacher_model,
        "prompt_version": teacher_prompt,
        "papers": len(rows),
        "artifact_status": "candidate_only",
        "quality_certified": False,
        "training_authorized": False,
        "source_audit_passed": False,
        "technical_checks_passed": False,
    }


def reject_symlinks(path: Path) -> None:
    if any(candidate.is_symlink() for candidate in (path, *path.parents)):
        raise ValueError(f"symlink paths are not accepted: {path}")


def candidate_manifest(data_dir: Path, replay: dict) -> tuple[Path, str]:
    """Validate the handoff and derive its cache from the exported manifest."""
    snapshot = Path(replay["input_snapshot"]).read_bytes()
    if hashlib.sha256(snapshot).hexdigest() != replay["input_snapshot_sha256"]:
        raise ValueError("input snapshot changed since preflight")
    copied = data_dir / "input_snapshot.jsonl"
    manifest_path = data_dir / "file_manifest.json"
    for path in (copied, manifest_path):
        reject_symlinks(path)
    if copied.read_bytes() != snapshot:
        raise ValueError(
            "candidate input_snapshot.jsonl does not exactly match the pinned snapshot"
        )
    manifest_bytes = manifest_path.read_bytes()
    manifest = strict_object(manifest_bytes.decode("utf-8"))
    config = manifest.get("source_config")
    if not isinstance(config, dict) or any(
        config.get(key) != value
        for key, value in {
            "model": replay["model"],
            "prompt_version": replay["prompt_version"],
            "replay_source": "input_snapshot",
            "input_snapshot_sha256": replay["input_snapshot_sha256"],
        }.items()
    ):
        raise ValueError("candidate source_config does not match the pinned replay")
    source = manifest.get("source_inputs", {}).get("input_snapshot", {})
    if (
        not isinstance(source, dict)
        or source.get("path") != replay["input_snapshot"]
        or source.get("sha256") != replay["input_snapshot_sha256"]
    ):
        raise ValueError("candidate manifest does not bind the original input snapshot")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("candidate file_manifest must declare its byte files")
    if {path.name for path in data_dir.iterdir()} != {*files, "file_manifest.json"}:
        raise ValueError("candidate directory contains undeclared or missing files")
    for name, entry in files.items():
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or name in {".", "..", "file_manifest.json"}
        ):
            raise ValueError("candidate manifest contains an unsafe filename")
        path = data_dir / name
        reject_symlinks(path)
        if (
            not isinstance(entry, dict)
            or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != entry.get("sha256")
        ):
            raise ValueError(f"candidate file hash mismatch: {name}")
    copied_entry = files.get("input_snapshot.jsonl", {})
    if (
        not isinstance(copied_entry, dict)
        or copied_entry.get("sha256") != replay["input_snapshot_sha256"]
    ):
        raise ValueError("candidate manifest does not bind the copied input snapshot")
    cache_value = config.get("cache_path")
    if not isinstance(cache_value, str) or not cache_value.strip():
        raise ValueError("candidate source_config must identify its response cache")
    cache = Path(cache_value)
    cache = cache if cache.is_absolute() else PROJECT_ROOT / cache
    return cache.resolve(), hashlib.sha256(manifest_bytes).hexdigest()


def verify_lora_source_audit(
    data_dir: Path, audit_dir: Path, replay: dict, manifest_sha256: str
) -> dict:
    _, current_manifest_sha = candidate_manifest(data_dir, replay)
    if current_manifest_sha != manifest_sha256:
        raise ValueError("candidate file_manifest.json changed during or after source audit")
    audit_path = audit_dir / "audit.json"
    reject_symlinks(audit_path)
    audit_bytes = audit_path.read_bytes()
    report = strict_object(audit_bytes.decode("utf-8"))
    expected = {
        "policy_version": "r7_source_candidate_v2",
        "artifact_status": "candidate_only",
        "material_condition_claim_support": "not_assessed",
        "data_dir": str(data_dir.resolve()),
    }
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "source audit policy, status or data directory does not match this candidate"
        )
    if (
        type(report.get("checks")) is not int
        or report["checks"] <= 0
        or report.get("issues") != []
        or type(report.get("errors_n")) is not int
        or report["errors_n"] != 0
        or type(report.get("api_calls")) is not int
        or report["api_calls"] != 0
        or report.get("technical_pass") is not True
        or report.get("technical_checks_passed", True) is not True
        or any(
            report.get(key) is not False
            for key in ("quality_certified", "training_authorized", "gpu_training")
        )
    ):
        raise ValueError("source audit failed or overstates candidate quality/authorization")
    return {
        "audit_path": str(audit_path),
        "audit_sha256": hashlib.sha256(audit_bytes).hexdigest(),
        "file_manifest_path": str(data_dir / "file_manifest.json"),
        "file_manifest_sha256": current_manifest_sha,
        "source_audit_passed": True,
        "technical_checks_passed": True,
    }


def export_lora_candidate(
    snapshot: Path,
    data_dir: Path,
    audit_dir: Path,
    *,
    model: str | None = None,
    prompt_version: str | None = None,
) -> int:
    """Standalone Make entry point sharing the same exact-source export/audit gate."""
    try:
        replay = preflight_lora_snapshot(snapshot, model, prompt_version)
        data_dir = data_dir if data_dir.is_absolute() else PROJECT_ROOT / data_dir
        audit_dir = audit_dir if audit_dir.is_absolute() else PROJECT_ROOT / audit_dir
        for path in (data_dir, audit_dir):
            reject_symlinks(path)
            if path.exists() and (not path.is_dir() or any(path.iterdir())):
                raise ValueError(f"output must be a new or empty directory: {path}")
        data_dir, audit_dir = data_dir.resolve(), audit_dir.resolve()
        if data_dir.is_relative_to(audit_dir) or audit_dir.is_relative_to(data_dir):
            raise ValueError("candidate and audit output directories must not overlap")
        command = [
            sys.executable,
            "scripts/prepare_lora_data.py",
            "--input-snapshot",
            replay["input_snapshot"],
            "--model",
            replay["model"],
            "--prompt-version",
            replay["prompt_version"],
            "--out-dir",
            str(data_dir),
        ]
        result = subprocess.run(command, cwd=PROJECT_ROOT, env=cpu_environment(), check=False)
        if result.returncode != 0:
            return result.returncode
        cache, manifest_sha = candidate_manifest(data_dir, replay)
        command = [
            sys.executable,
            "scripts/audit_lora_data.py",
            "--data-dir",
            str(data_dir),
            "--cache",
            str(cache),
            "--out-dir",
            str(audit_dir),
        ]
        result = subprocess.run(command, cwd=PROJECT_ROOT, env=cpu_environment(), check=False)
        if result.returncode != 0:
            return result.returncode
        verify_lora_source_audit(data_dir, audit_dir, replay, manifest_sha)
        return 0
    except (OSError, ValueError, TypeError, AttributeError) as error:
        print(f"LoRA replay rejected: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
