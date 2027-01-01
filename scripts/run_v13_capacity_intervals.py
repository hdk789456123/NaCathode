"""Evaluate only the missing interval estimates, retaining the original point predictions."""

from datetime import datetime
from pathlib import Path

from backend.infrastructure.eval.dev_v13 import ROOT, check, read, sha
from scripts.run_v13_prediction_dev import SEED, write
from scripts.run_v13_stage5_followup import SOURCE, intervals


def main():
    check(
        sha(SOURCE / "sha256.json")
        == "3218e1a7c725e6c2b56c0c132b1dd0b6f6d4499d5d32d7cc95c0e22f22464dc0",
        "A snapshot",
    )
    files = read(SOURCE / "sha256.json")
    for name in ["specific_capacity.json", "paper.json", "composition.json"]:
        check(sha(SOURCE / name) == files[name], name)
    data = read(SOURCE / "specific_capacity.json")
    now = datetime.now().astimezone()
    out = ROOT / "outputs/stage5-v6/capacity-intervals" / now.strftime("dev-A-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    write(
        out / "protocol.json",
        dict(
            started=now.isoformat(),
            source=str(SOURCE.relative_to(ROOT)),
            seed=SEED,
            scope="A only, PDF extraction labels, exploratory",
            unit="mAh/g",
            inputs=files,
            registration=False,
            external_calls=0,
            code={
                str(p.relative_to(ROOT)): sha(p)
                for p in [
                    Path(__file__).resolve(),
                    ROOT / "scripts/run_v13_stage5_followup.py",
                    ROOT / "scripts/run_v13_prediction_dev.py",
                    ROOT / "backend/infrastructure/ml/train.py",
                    ROOT / "backend/infrastructure/eval/dev_v13.py",
                ]
            },
        ),
    )
    metrics = {}
    for axis in ("paper", "composition"):
        result = intervals(data, axis)
        ledger = result.pop("predictions")
        for old, row in zip(read(SOURCE / f"{axis}.json"), ledger, strict=True):
            check((old["id"], old["fold"]) == (row["id"], row["fold"]), "fold drift")
        for measure in ("mean", "median"):
            result[measure + "_width_mAh_g"] = result.pop(measure + "_width_percentage_points")
        write(out / f"{axis}.json", ledger)
        metrics[axis] = result
        print(axis, result["coverage"], result["mean_width_mAh_g"], result["raw_crossed"])
    write(out / "report.json", metrics)
    write(out / "sha256.json", {p.name: sha(p) for p in sorted(out.glob("*.json"))})


if __name__ == "__main__":
    main()
