"""AI-assisted B: freeze measurement assignments before opening restored rows."""

import json
from collections import Counter, defaultdict
from dataclasses import replace

from backend.infrastructure.eval.v13_e1_diagnostics import _label, sample_index
from backend.infrastructure.eval.v13_extraction_scoring import Record, maximum_record_pairs
from backend.infrastructure.eval.v13_paired_scoring import score_recovery
from backend.infrastructure.eval.v13_stats import Unit, compare
from scripts.v13_explore_inputs import OUT, ROOT, check, d, read, save

B = ROOT / "outputs/stage3-v6/ai-exploratory"
G = ROOT / "outputs/stage4-v6"


def run():
    cfg = read(B / "scope.json")
    check(
        d.sha(B / "scope.json")
        == "5dd4dd4bd63d8095f14f65a260df4a1317f3090aeee4442d2a4e507a07f442a5",
        "B",
    )
    check(d.sha(B / "reference.csv") == cfg["files"]["reference.csv"], "B labels")
    refs = defaultdict(list)
    before = defaultdict(list)
    names = {}

    def make(x, key, p, ref=False):
        name = _label(x["material_mention"])
        fields = {k: float(x[k]) if x.get(k) not in (None, "") else None for k in d.FIELDS}
        fields["cell_type"] = x.get("cell_type") or "unknown"
        return Record(
            key,
            names[p].get(name, name),
            x["property"],
            float(x["value"]),
            x["unit"],
            fields,
            paper_id=p,
        )

    for x in d.csv_rows(B / "reference.csv"):
        p = x["paper_id"]
        if p not in names:
            names[p] = sample_index([a for a in cfg["sample_groups"] if a["paper_id"] == p], p)
        refs[p].append(make(x, x["id"], p, True))
    nodes = G / "snapshot/nodes.jsonl"
    check(
        d.sha(nodes) == read(nodes.parent / "manifest.json")["output_sha256"]["nodes.jsonl"], "G2"
    )
    digests = {}
    for x in d.rows(nodes):
        p = x.get("paper_id")
        if x["_label"] == "Measurement" and p in refs and x["data_origin"] == "pdf_model":
            before[p].append(make(json.loads(x["source_record_json"]), x["id"], p))
            digests[x["id"]] = x["source_record_sha256"]

    def base(rows):
        return [replace(r, conditions={}) for r in sorted(rows, key=lambda r: r.key)]

    links = {}
    for p in sorted(refs):
        pairs = maximum_record_pairs(base(refs[p]), base(before[p]))
        links[p] = dict.fromkeys(x.key for x in before[p])
        links[p].update({b.key: a.key for a, b in pairs})
    pre = OUT / "assignments.json"
    if not pre.exists():
        save(pre, links)
    check(read(pre) == links, "fixed links")
    after = defaultdict(list)
    view = G / "g3-final/view.jsonl"
    check(d.sha(view) == read(view.parent / "report.json")["sha256"]["view.jsonl"], "G3")
    for row in d.rows(view):
        k = row["measurement_id"]
        if k in digests:
            check(digests[k] == row["source_record_sha256"], "identity")
            x = row["record"]
            after[x["paper_id"]].append(make(x, k, x["paper_id"]))
    units = []
    runs = {"G2": {}, "G3": {}}
    details = {}
    fields = Counter()
    for p in sorted(refs):
        unit = Unit(p, (p,), len(refs[p]))
        units.append(unit)
        scores, details[p] = score_recovery(unit, refs[p], before[p], after[p], links[p])
        for key, val in scores.items():
            runs[key][p] = val
        for key in ("correct", "incorrect", "unknown"):
            fields[key] += details[p]["added_fields"][key]
    report = compare("G", units, runs, seed=20261224)
    report.update(
        fixed=d.sha(pre),
        rows=len(digests),
        fields=fields,
        scope="AI-assisted B, 5 absent references excluded",
        details=details,
    )
    print({k: v for k, v in report.items() if k != "details"})
    path = OUT / "G.json"
    if path.exists():
        check(read(path) == json.loads(json.dumps(report)), "G2/G3 pair parity")
    else:
        save(path, report)


if __name__ == "__main__":
    run()
