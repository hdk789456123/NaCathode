"""Offline helpers for the recorded six-paper pilot. No submissions."""

import sys
from pathlib import Path

from backend.infrastructure.ingestion.llm_extraction import (
    batch_file as bf,  # noqa: F401 (offline replay import)
)

if __name__ == "__main__":
    raise SystemExit("The six-paper pilot is closed. Use make reproduce for v1.3 scoring.")

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs/eval/v1.3/inputs/P1-calibration/batch-six"
sys.path.insert(0, str(ROOT / "outputs/eval/v1.1/P1-calibration/structured-six-v12"))
import batch as a


def requests():
    jobs = a.prepare()
    a.check(jobs == a.read(a.D / "jobs.json"), "changed pilot")
    return {
        j["pid"] + "-" + j["batch"]: dict(j["payload"], model="qwen3.7-plus", max_tokens=8704)
        for j in jobs
    }
