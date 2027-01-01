"""Offline orchestration checks; all subprocesses and project paths are isolated."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def exporter(tmp_path: Path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "export_lora_candidate",
        Path(__file__).resolve().parents[2] / "scripts/export_lora_candidate.py",
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "PROJECT_ROOT", tmp_path)
    script.snapshot = tmp_path / "input_snapshot.jsonl"
    script.snapshot.write_text("".join(json.dumps(row) + "\n" for row in _snapshot_rows()))
    return script


def _snapshot_rows():
    return [
        {
            "paper_id": paper_id,
            "replay_config": {
                "model": "qwen3.7-plus",
                "prompt_version": "extract_v2",
                "batch_char_budget": budget,
                "modalities": ["caption", "table", "text"],
            },
        }
        for paper_id, budget in (("P101", 6000), ("P0543", 2000))
    ]


def _mock_processes(monkeypatch, exporter, *, audit_override=None, tamper=None):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        script = command[1]
        if script == "scripts/prepare_lora_data.py":
            data_dir = Path(command[command.index("--out-dir") + 1])
            data_dir.mkdir(parents=True, exist_ok=True)
            snapshot = Path(command[command.index("--input-snapshot") + 1])
            snapshot_bytes = snapshot.read_bytes()
            digest = hashlib.sha256(snapshot_bytes).hexdigest()
            (data_dir / "input_snapshot.jsonl").write_bytes(snapshot_bytes)
            for filename in ("train.jsonl", "val.jsonl", "provenance.jsonl", "summary.json"):
                (data_dir / filename).write_text("{}\n")
            manifest = {
                "source_config": {
                    "model": command[command.index("--model") + 1],
                    "prompt_version": command[command.index("--prompt-version") + 1],
                    "replay_source": "input_snapshot",
                    "input_snapshot_sha256": digest,
                    "cache_path": "data/cache/teacher.sqlite",
                },
                "source_inputs": {"input_snapshot": {"path": str(snapshot), "sha256": digest}},
                "files": {"input_snapshot.jsonl": {"sha256": digest}},
            }
            manifest["files"].update(
                {
                    path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    for path in data_dir.iterdir()
                }
            )
            (data_dir / "file_manifest.json").write_text(json.dumps(manifest))
        if script == "scripts/audit_lora_data.py":
            data_dir = Path(command[command.index("--data-dir") + 1])
            audit_dir = Path(command[command.index("--out-dir") + 1])
            audit_dir.mkdir(parents=True, exist_ok=True)
            report = {
                "policy_version": "r7_source_candidate_v2",
                "artifact_status": "candidate_only",
                "quality_certified": False,
                "training_authorized": False,
                "material_condition_claim_support": "not_assessed",
                "api_calls": 0,
                "gpu_training": False,
                "errors_n": 0,
                "technical_pass": True,
                "checks": 20,
                "issues": [],
                "data_dir": str(data_dir.resolve()),
                **(audit_override or {}),
            }
            (audit_dir / "audit.json").write_text(json.dumps(report))
            if tamper in {"snapshot", "copy", "manifest", "train", "provenance"}:
                target = {
                    "snapshot": exporter.snapshot,
                    "copy": data_dir / "input_snapshot.jsonl",
                    "manifest": data_dir / "file_manifest.json",
                    "train": data_dir / "train.jsonl",
                    "provenance": data_dir / "provenance.jsonl",
                }[tamper]
                target.write_bytes(target.read_bytes() + b" ")
            elif tamper in {"missing_audit", "missing_manifest", "missing_copy"}:
                target = {
                    "missing_audit": audit_dir / "audit.json",
                    "missing_manifest": data_dir / "file_manifest.json",
                    "missing_copy": data_dir / "input_snapshot.jsonl",
                }[tamper]
                target.unlink()
            elif tamper == "audit_symlink":
                evidence = audit_dir / "elsewhere.json"
                (audit_dir / "audit.json").rename(evidence)
                (audit_dir / "audit.json").symlink_to(evidence)
            elif tamper == "undeclared":
                (data_dir / "unbound.jsonl").write_text("{}\n")
            elif tamper == "candidate_symlink":
                target = data_dir / "train.jsonl"
                target.unlink()
                target.symlink_to(data_dir / "val.jsonl")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(exporter.subprocess, "run", run)
    return calls


def test_standalone_lora_export_has_independent_source_audit(exporter, monkeypatch):
    calls = _mock_processes(monkeypatch, exporter)
    assert (
        exporter.export_lora_candidate(
            exporter.snapshot, Path("candidate"), Path("candidate.source_audit")
        )
        == 0
    )
    assert [command[1] for command, _ in calls] == [
        "scripts/prepare_lora_data.py",
        "scripts/audit_lora_data.py",
    ]
    assert not (exporter.PROJECT_ROOT / "outputs/overnight").exists()


@pytest.mark.parametrize("old_output", ["candidate", "candidate.source_audit"])
def test_standalone_lora_preserves_nonempty_old_outputs(exporter, monkeypatch, old_output):
    old = exporter.PROJECT_ROOT / old_output
    old.mkdir()
    marker = old / "preserved.txt"
    marker.write_text("old evidence")
    calls = _mock_processes(monkeypatch, exporter)
    assert (
        exporter.export_lora_candidate(
            exporter.snapshot, Path("candidate"), Path("candidate.source_audit")
        )
        == 2
    )
    assert calls == []
    assert marker.read_text() == "old evidence"


def _make(tmp_path, target, *variables):
    fake_python = tmp_path / "fake_python"
    calls_path = tmp_path / "make_calls.jsonl"
    fake_python.write_text(
        f"#!{sys.executable}\nimport json,sys\nfrom pathlib import Path\n"
        f"with Path({str(calls_path)!r}).open('a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
    )
    fake_python.chmod(0o755)
    result = subprocess.run(
        [
            "make",
            "-f",
            str(Path(__file__).resolve().parents[2] / "Makefile"),
            target,
            f"PY={fake_python}",
            *variables,
        ],
        cwd=tmp_path,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    calls = (
        [json.loads(line) for line in calls_path.read_text().splitlines()]
        if calls_path.exists()
        else []
    )
    return result, calls


def test_make_lora_data_requires_explicit_output_before_any_python(tmp_path):
    snapshot = tmp_path / "frozen.jsonl"
    snapshot.write_text("{}")
    result, calls = _make(tmp_path, "lora-data", f"LORA_INPUT_SNAPSHOT={snapshot}")
    assert result.returncode == 2 and calls == []


def test_make_lora_data_uses_shared_export_and_audit_gate(tmp_path):
    snapshot = tmp_path / "frozen.jsonl"
    snapshot.write_text("{}")
    result, calls = _make(
        tmp_path, "lora-data", f"LORA_INPUT_SNAPSHOT={snapshot}", "LORA_OUT=candidate"
    )
    assert result.returncode == 0 and len(calls) == 1
    assert calls[0][0] == "-c" and "export_lora_candidate" in calls[0][1]
    assert calls[0][2:5] == [str(snapshot), "candidate", "candidate.source_audit"]


@pytest.mark.parametrize(
    "tamper",
    [
        "snapshot",
        "copy",
        "manifest",
        "train",
        "provenance",
        "missing_audit",
        "missing_manifest",
        "missing_copy",
        "audit_symlink",
        "undeclared",
        "candidate_symlink",
    ],
)
def test_export_rejects_changed_or_missing_evidence(exporter, monkeypatch, tamper):
    _mock_processes(monkeypatch, exporter, tamper=tamper)
    assert exporter.export_lora_candidate(exporter.snapshot, Path("candidate"), Path("audit")) == 2


def test_export_rejects_training_claim(exporter, monkeypatch):
    _mock_processes(monkeypatch, exporter, audit_override={"training_authorized": True})
    assert exporter.export_lora_candidate(exporter.snapshot, Path("candidate"), Path("audit")) == 2
