"""Run the offline acceptance stack with a copy of Chroma and the project's existing Neo4j."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from dotenv import dotenv_values

from scripts.check_docker_retrieval_paths import PROFILE, RELEASE, inspect_paths, paths, require

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "nacathode-local:v13-cpu"
NODE = "public.ecr.aws/docker/library/node:22-slim"
PROJECT = "sib-v13-acceptance"


def stack(root, home, copy, *, network=None):
    def mount(src, dest=None, *, readonly=True):
        return {
            "type": "bind",
            "source": str(src),
            "target": str(dest or src),
            "read_only": readonly,
            "bind": {"create_host_path": False},
        }

    reviews = root / RELEASE / "inputs/reviews.json"
    # RC3 recorded the original absolute path. New corpora bind the canonical path.
    frozen_reviews = root / "outputs/eval/v1.1/P1-calibration/seven-review/reviews.json"
    resources = paths(root, home)[3:] + [
        home / ".cache/huggingface/hub/models--OFA-Sys--chinese-clip-vit-base-patch16",
        root / "data/raw",
        root / "data/processed/image_index.jsonl",
        root / "data/processed/mineru",
    ]
    api = {
        "image": IMAGE,
        "ports": ["127.0.0.1:8313:8000"],
        "user": f"{os.getuid()}:{os.getgid()}",
        "networks": ["default", "graph"],
        "environment": {
            "NEO4J_PASSWORD": None,
            "NEO4J_URI": "bolt://sib-neo4j:7687",
            "HOME": str(home),
            "API_RETRIEVAL_PROFILE": str(root / PROFILE),
            "GRAPH_QUERY_ENABLED": "true",
            "GRAPH_QUERY_TEXT2CYPHER": "false",
            "API_AUTH_ENABLED": "false",
            "MEMORY_ENABLED": "false",
            "MCP_ENABLED": "false",
            "MCP_PRE_ANSWER_ENABLED": "false",
            "CHAT_PRIMARY_PROVIDER": "none",
            "CHAT_FAST_PROVIDER": "none",
            "CHAT_JUDGE_PROVIDER": "none",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "LANGCHAIN_TRACING_V2": "false",
            "LANGSMITH_TRACING": "false",
            "ANONYMIZED_TELEMETRY": "False",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "OMP_NUM_THREADS": "2",
            "MPLCONFIGDIR": "/tmp/mpl",
        },
        "volumes": [mount(p) for p in resources]
        + [
            mount(reviews),
            mount(reviews, frozen_reviews),
            mount(copy, root / RELEASE / "index/chroma", readonly=False),
        ],
        "healthcheck": {
            "test": ["CMD", "curl", "-fsS", "http://127.0.0.1:8000/health"],
            "interval": "5s",
            "timeout": "5s",
            "retries": 20,
        },
    }
    inputs = (
        "app components features lib next.config.ts package-lock.json package.json "
        "postcss.config.mjs tsconfig.json vitest.setup.ts"
    )
    ui = {
        "image": NODE,
        "working_dir": "/app",
        "ports": ["127.0.0.1:3313:3000"],
        "environment": {
            "BACKEND_URL": "http://api:8000",
            "NEXT_PUBLIC_API_BASE_URL": "/api",
            "NEXT_TELEMETRY_DISABLED": "1",
        },
        "volumes": [mount(root / "frontend" / p, "/source/" + p) for p in inputs.split()],
        "command": [
            "sh",
            "-ec",
            "cp -R /source/. . && npm ci --no-fund --no-audit && npm run build && npm start",
        ],
        "healthcheck": {
            "test": [
                "CMD",
                "node",
                "-e",
                "fetch('http://127.0.0.1:3000/').then(r=>process.exit(r.ok?0:1))",
            ],
            "interval": "5s",
            "timeout": "5s",
            "retries": 72,
        },
    }
    return {
        "services": {"api": api, "ui": ui},
        "networks": {"graph": {"external": True, "name": network or f"{root.name.lower()}_default"}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("up", "down", "ps"))
    action = parser.parse_args().action
    endpoint = (
        os.environ.get("DOCKER_HOST")
        or subprocess.check_output(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True
        ).strip()
    )
    require(endpoint.startswith("unix://"), "local Docker socket required")
    env = os.environ.copy()
    state = ROOT / "outputs/stage8-v6/local-stack"
    profile = json.loads((ROOT / PROFILE).read_text())
    copy = state / ("chroma-" + profile["index_manifest_sha256"])
    if action == "up":
        inspect_paths(ROOT)
        workdir = subprocess.check_output(
            ["docker", "image", "inspect", IMAGE, "--format", "{{.Config.WorkingDir}}"], text=True
        ).strip()
        require(workdir == str(ROOT), "rebuild local image with PROJECT_DIR set to project root")
        password = dotenv_values(ROOT / ".env", interpolate=False).get("NEO4J_PASSWORD")
        require(bool(password), "NEO4J_PASSWORD missing")
        env["NEO4J_PASSWORD"] = password
        state.mkdir(parents=True, exist_ok=True)
        if not copy.exists():
            with tempfile.TemporaryDirectory(dir=state) as temp:
                fresh = Path(temp) / "copy"
                shutil.copytree(ROOT / RELEASE / "index/chroma", fresh)
                fresh.rename(copy)
        require(copy.is_dir() and not copy.is_symlink(), "invalid Chroma copy")
    args = ["docker", "compose", "--env-file", os.devnull, "-p", PROJECT, "-f", "-", action]
    if action == "up":
        args += ["--pull", "never", "--wait", "--wait-timeout", "420"]
    subprocess.run(
        args,
        cwd=ROOT,
        input=json.dumps(stack(ROOT, Path.home(), copy, network=env.get("NEO4J_DOCKER_NETWORK"))),
        text=True,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
