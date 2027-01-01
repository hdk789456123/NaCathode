"""Check delivery inputs without loading a user environment, corpus, or model."""

import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
EXTRACTOR = "backend.infrastructure.ingestion.llm_extraction"


def test_packaged_extractor_includes_its_runtime_prompts():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    patterns = config["tool"]["setuptools"].get("package-data", {}).get(EXTRACTOR, [])
    base = ROOT.joinpath(*EXTRACTOR.split("."))
    matched = {p for pattern in patterns for p in base.glob(pattern)}
    expected = set((base / "prompts").glob("*.md"))
    assert base / "prompts/extract_pdf_v3.md" in expected
    assert matched == expected


def test_backend_build_context_is_limited_to_runtime_inputs():
    rules = [
        line.strip()
        for line in (ROOT / ".dockerignore").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert rules[0] == "**"
    allowed = {line[1:] for line in rules if line.startswith("!")}
    assert allowed == {
        "requirements.txt",
        "pyproject.toml",
        "backend/**/*.py",
        "backend/infrastructure/ingestion/llm_extraction/prompts/*.md",
        "scripts/*.py",
        "scripts/supervise_extraction.sh",
        "run_api.py",
        "config/retrieval-full.json",
        "config/pdf-extraction-exclusions.json",
        "config/pdf_audit_rules.json",
        "mcp_servers.json",
        ".env.example",
        "README.md",
        "ARCHITECTURE.md",
    }
    assert "**/graphify-out/**" in rules[rules.index("!backend/**/*.py") + 1 :]
    for item in allowed:
        assert any(ROOT.glob(item)), item


def test_frontend_mounts_only_read_only_sources_and_manifests():
    frontend = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"][
        "nacathode_frontend"
    ]
    assert not frontend.get("env_file")
    inputs = {}
    for volume in frontend["volumes"]:
        source, target, mode = volume.split(":")
        assert mode == "ro" and source.startswith("./frontend/")
        assert (ROOT / source).exists() and not (ROOT / source).is_symlink()
        inputs[source.removeprefix("./frontend/")] = target
    assert inputs == {
        **{
            name: "/app/" + name
            for name in (
                "app",
                "components",
                "features",
                "lib",
                "package.json",
                "package-lock.json",
                "next.config.ts",
                "postcss.config.mjs",
                "vitest.setup.ts",
            )
        },
        "tsconfig.json": "/tmp/tsconfig.json",
    }
    assert "cp /tmp/tsconfig.json /app/tsconfig.json" in frontend["command"]
    assert set(frontend["environment"]) == {
        "NEXT_PUBLIC_API_BASE_URL",
        "BACKEND_URL",
        "BACKEND_API_AUTH_TOKEN",
    }
