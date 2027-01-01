"""Descriptive G8 strata and G9 evidence inventory. Only A, no cross-paper matching."""

import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from backend.infrastructure.eval import dev_v13 as dev


def summarize(records, mode):
    bins = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    for r in records:
        if r["property"] != ("capacity_retention" if mode == "dopant" else "specific_capacity"):
            continue
        c = r["after"]
        phase = r["phase"]
        if mode == "phase":
            arm = phase
        elif mode == "dopant":
            arm = r["dopant"]
        else:
            arm = c["voltage_high_V"]
        counts[str(arm)] += 1
        if arm is None or r["family"] is None or r["cell"] not in ("half", "full"):
            continue
        if (
            c["cycle_number"] is None
            or c["voltage_low_V"] is None
            or (c["current_density_mA_g"] is None and c["c_rate"] is None)
        ):
            continue
        temp = c["temperature_C"]
        if temp is None:
            temp = r["changes"].get("temperature_label", {}).get("value")
        if temp is None or c["voltage_high_V"] is None:
            continue
        key = (
            r["paper"],
            r["family"],
            r["cell"],
            temp,
            c["cycle_number"],
            c["c_rate"],
            c["current_density_mA_g"],
            c["voltage_low_V"],
        )
        if mode == "voltage":
            key += (r["sample"],)
        else:
            key += (c["voltage_high_V"],)
        if mode == "dopant":
            if not phase:
                continue
            key += (phase,)
        bins[key][arm].append(
            dict(id=r["id"], value=r["y"], page=r["page"], material=r["material"])
        )
    pairs = [dict(stratum=k, arms=v) for k, v in bins.items() if len(v) > 1]
    return dict(
        raw_counts=counts,
        complete_strata=len(bins),
        matched=pairs,
        papers=sorted({p["stratum"][0] for p in pairs}),
    )


def run():
    start = time.monotonic()
    now = datetime.now().astimezone()
    out = dev.ROOT / "outputs/eval/v1.3/G8-G9" / now.strftime("dev-A-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    print(out)
    a = dev.sources()
    manifest, nodes = dev.graph_files()
    snapshot = manifest.parent.parent / "snapshot"
    mats = snapshot / "materials.jsonl"
    dev.check(
        dev.sha(snapshot / "manifest.json")
        == dev.read(manifest)["inputs"]["snapshot/manifest.json"],
        "snapshot",
    )
    dev.check(
        dev.sha(mats) == dev.read(snapshot / "manifest.json")["output_sha256"][mats.name],
        "materials",
    )
    lookup = defaultdict(list)
    for m in dev.rows(mats):
        if m["paper_id"] in a:
            lookup[m["paper_id"], m["mention"], m["formula"]].append(m)
    records = list(dev.measurements(a, nodes))
    for r in records:
        matches = lookup[r["paper"], r["material"], r["formula"]]
        m = matches[0] if len(matches) == 1 else {}
        s = m.get("structure_type") or ""
        phase = re.fullmatch(r"(P2|O3)(?:[- ](?:type|phase))?(?: layered(?: structure)?)?", s, re.I)
        r.update(
            phase=phase[1].upper() if phase else None,
            family=m.get("family"),
            dopant=("reported" if m.get("dopants") else "unspecified") if m else None,
        )
    results = {k: summarize(records, k) for k in ("phase", "dopant", "voltage")}
    paths = [
        Path(__file__).resolve(),
        Path(dev.__file__),
        mats,
        manifest,
        nodes,
        dev.P0 / "pools.csv",
        dev.REGISTRY,
    ]
    cases = {}
    for p, marker in (("P0357", "50.41"), ("P2095", "100.8")):
        md = Path(a[p]["md_path"])
        paths.append(md)
        lines = [i for i, line in enumerate(md.read_text().splitlines(), 1) if marker in line]
        cases[p] = dict(
            doi=a[p]["doi"], lines=lines, records=[r for r in records if r["paper"] == p]
        )
    report = dict(
        started=now.isoformat(),
        command="python -B -m scripts.run_v13_material_dev",
        scope="A descriptive only",
        sha256={str(p.relative_to(dev.ROOT)): dev.sha(p) for p in paths},
        fee_cny=0,
        families=Counter(r["family"] or "unresolved" for r in records),
        results=results,
        cases=cases,
        seconds=time.monotonic() - start,
    )
    with (out / "report.json").open("x") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(report["families"])
    for k, v in results.items():
        print(k, v["raw_counts"], v["complete_strata"], len(v["matched"]), v["papers"])
        for pair in v["matched"][:4]:
            print(
                pair["stratum"],
                {
                    arm: [(r["material"], r["value"]) for r in rr]
                    for arm, rr in pair["arms"].items()
                },
            )
    print({k: v["lines"] for k, v in cases.items()})


if __name__ == "__main__":
    run()
