"""No corpus. Exercise the chain from frozen bytes to paired v1.3 counts."""

import json
from hashlib import sha256

import pytest

from backend.infrastructure.eval import v13_extraction_files as files

ARMS = ("E1-PDF", "E1-MD")


def write(path, obj):
    path.write_text(json.dumps(obj) + "\n")


def row(p="x", value=100):
    return dict(
        paper_id=p,
        material_mention="sample",
        property="specific_capacity",
        value=value,
        unit="mAh/g",
        c_rate=1,
    )


def setup(root):
    write(
        root / "protocol.json",
        dict(
            version="v1.3",
            task="E",
            scope="full_paper",
            dataset="synthetic",
            seed=7,
            condition_fields=["c_rate"],
        ),
    )
    write(root / "roster.json", [dict(paper_id=p, source=p, references=1) for p in ("x", "y")])
    (root / "reference.jsonl").write_text(json.dumps(row()) + "\n" + json.dumps(row("y")) + "\n")
    binding = files.input_binding(root)
    for arm in ARMS:
        data = (
            [row(), row(), dict(row(), material_mention="")] if arm == "E1-PDF" else [row("y", 200)]
        )
        (root / f"{arm}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
        items = (
            [
                dict(paper_id="x", status="success", rows=3),
                dict(paper_id="y", status="failed", rows=0, error="timeout"),
            ]
            if arm == "E1-PDF"
            else [
                dict(paper_id="x", status="success", rows=0),
                dict(paper_id="y", status="success", rows=1),
            ]
        )
        write(
            root / f"{arm}.json",
            dict(
                arm=arm,
                binding=binding,
                items=items,
                sha256=sha256((root / f"{arm}.jsonl").read_bytes()).hexdigest(),
            ),
        )
    return binding


def score(root, binding):
    receipt = {arm: sha256((root / f"{arm}.json").read_bytes()).hexdigest() for arm in ARMS}
    return files.score_files(root, binding, manifests=receipt)


def test_full_chain_retains_every_row_and_execution_failure(tmp_path):
    binding = setup(tmp_path)
    report = score(tmp_path, binding)
    assert report["totals"] == [[2, 5], [0, 3]]
    assert report["difference"] == pytest.approx(0.4)
    assert report["failures"] == [1, 0]
    assert report["references"] == 2
    assert report["binding"] == binding
    assert report["papers"]["E1-PDF"]["x"]["invalid_lines"] == [3]
    assert report["papers"]["E1-PDF"]["x"]["fp"] == 2
    assert report["papers"]["E1-PDF"]["y"]["fn"] == 1
    assert report["papers"]["E1-MD"]["x"]["status"] == "success"
    assert report["papers"]["E1-MD"]["x"]["fn"] == 1
    assert len(report["artifacts"]) == 4
    assert report["known_fields"]["E1-PDF"]["micro_f1"] == pytest.approx(0.4)


def test_frozen_alias_and_unknown_field_drive_primary_totals(tmp_path):
    setup(tmp_path)
    path = tmp_path / "protocol.json"
    aliases = [dict(paper_id="y", canonical="sample", aliases=["alias"], source="p2")]
    write(
        path,
        dict(
            json.loads(path.read_text()),
            condition_fields=["c_rate", "temperature_C"],
            sample_groups=aliases,
        ),
    )
    write(tmp_path / "E1-MD.jsonl", dict(row("y"), material_mention="alias", temperature_C=25))
    binding = files.input_binding(tmp_path)
    for arm in ARMS:
        path = tmp_path / f"{arm}.json"
        digest = sha256((tmp_path / f"{arm}.jsonl").read_bytes()).hexdigest()
        write(path, dict(json.loads(path.read_text()), sha256=digest, binding=binding))
    report = score(tmp_path, binding)
    assert report["totals"][1] == [2, 3]
    assert report["difference"] == pytest.approx(0.4 - 2 / 3)
    assert report["known_fields"]["E1-MD"] == dict(hits=1, micro_f1=2 / 3, unjudged_fields=1)


@pytest.mark.parametrize(
    "name", ["protocol.json", "roster.json", "reference.jsonl", "E1-MD.jsonl", "E1-PDF.jsonl"]
)
def test_even_whitespace_changes_break_frozen_file_binding(tmp_path, name):
    binding = setup(tmp_path)
    path = tmp_path / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        score(tmp_path, binding)


@pytest.mark.parametrize(
    "change",
    [
        "arm",
        "scorer",
        "missing",
        "duplicate",
        "extra",
        "unrun",
        "failed_with_rows",
        "missing_error",
        "count",
        "fractional",
    ],
)
def test_reject_ambiguous_run_or_incomplete_denominator(tmp_path, change):
    binding = setup(tmp_path)
    path = tmp_path / "E1-PDF.json"
    doc = json.loads(path.read_text())
    items = doc["items"]
    if change == "arm":
        doc["arm"] = "E1-MD"
    elif change == "scorer":
        doc["binding"]["scorer"] = "0" * 64
    elif change == "missing":
        items.pop()
    elif change == "duplicate":
        items.append(items[0])
    elif change == "extra":
        items.append(dict(items[0], paper_id="z"))
    elif change == "unrun":
        items[1]["status"] = "unrun"
    elif change == "failed_with_rows":
        items[0].update(status="failed", error="truncated")
    elif change == "missing_error":
        del items[1]["error"]
    elif change == "count":
        items[0]["rows"] = 2
    else:
        items[0]["rows"] = 3.0
    write(path, doc)
    with pytest.raises(ValueError):
        score(tmp_path, binding)


@pytest.mark.parametrize(
    "bad", ["{}", "{", "", '{"paper_id":"x","paper_id":"x"}', '{"paper_id":"z"}']
)
def test_unassignable_lines_never_disappear(tmp_path, bad):
    binding = setup(tmp_path)
    path = tmp_path / "E1-PDF.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:2] + [bad]) + "\n")
    meta = tmp_path / "E1-PDF.json"
    write(meta, dict(json.loads(meta.read_text()), sha256=sha256(path.read_bytes()).hexdigest()))
    with pytest.raises(ValueError):
        score(tmp_path, binding)


@pytest.mark.parametrize(
    "change",
    [
        "scope",
        "version",
        "pool",
        "source",
        "paper",
        "nref",
        "invalid_gold",
        "empty_roster",
        "undeclared_condition",
    ],
)
def test_invalid_inputs_rejected_even_if_self_consistently_rehashed(tmp_path, change):
    setup(tmp_path)
    protocol = tmp_path / "protocol.json"
    roster = tmp_path / "roster.json"
    reference = tmp_path / "reference.jsonl"
    p = json.loads(protocol.read_text())
    r = json.loads(roster.read_text())
    if change == "scope":
        p["scope"] = "single_target"
    if change == "version":
        p["version"] = "v1.1"
    if change == "pool":
        p["dataset"] = "legacy"
    if change == "source":
        r[1]["source"] = "x"
    if change == "paper":
        r[1]["paper_id"] = "x"
    if change == "nref":
        r[1]["references"] = 2
    if change == "empty_roster":
        r = []
    if change == "invalid_gold":
        reference.write_text(reference.read_text().replace('"sample"', '""'))
    if change == "undeclared_condition":
        p["condition_fields"] = ["typo"]
    write(protocol, p)
    write(roster, r)
    with pytest.raises(ValueError):
        binding = files.input_binding(tmp_path)
        for arm in ARMS:
            path = tmp_path / f"{arm}.json"
            write(path, dict(json.loads(path.read_text()), binding=binding))
        score(tmp_path, binding)


def test_receipt_pins_status_even_if_rows_and_counts_are_unchanged(tmp_path):
    binding = setup(tmp_path)
    receipt = {arm: sha256((tmp_path / f"{arm}.json").read_bytes()).hexdigest() for arm in ARMS}
    p = tmp_path / "E1-PDF.json"
    meta = json.loads(p.read_text())
    meta["items"][1] = {"paper_id": "y", "status": "success", "rows": 0}
    write(p, meta)
    with pytest.raises(ValueError, match="manifest digest"):
        files.score_files(tmp_path, binding, manifests=receipt)


@pytest.mark.parametrize("missing", ["material_mention", "property", "unit", "value", "c_rate"])
def test_known_paper_with_missing_field_counts_in_denominator(tmp_path, missing):
    binding = setup(tmp_path)
    path = tmp_path / "E1-MD.jsonl"
    missing_row = row("y")
    del missing_row[missing]
    write(path, missing_row)
    meta = tmp_path / "E1-MD.json"
    write(meta, dict(json.loads(meta.read_text()), sha256=sha256(path.read_bytes()).hexdigest()))
    r = score(tmp_path, binding)
    assert r["totals"][1] == [0, 3]
    assert r["papers"]["E1-MD"]["y"]["fp"] == 1
    assert r["papers"]["E1-MD"]["y"]["fn"] == 1


def test_independent_pdf_only_scoring(tmp_path):
    setup(tmp_path)
    protocol = tmp_path / "protocol.json"
    write(
        protocol,
        dict(
            json.loads(protocol.read_text()),
            stage=3,
            scoring="known_fields_v1",
            condition_fields=list(files.schemas.CONDITION_FIELDS),
        ),
    )
    for ext in ("json", "jsonl"):
        (tmp_path / f"E1-MD.{ext}").unlink()
    path = tmp_path / "E1-PDF.jsonl"
    write(path, dict(row(), cell_type="half", conditions={"c_rate": 1, "temperature_C": 25}))
    binding = files.input_binding(tmp_path)
    receipt = tmp_path / "E1-PDF.json"
    data = json.loads(receipt.read_text())
    data["items"][0]["rows"] = 1
    write(receipt, dict(data, binding=binding, sha256=sha256(path.read_bytes()).hexdigest()))
    report = files.score_stage3(
        tmp_path, binding, manifest=sha256(receipt.read_bytes()).hexdigest()
    )
    assert report["micro_f1"] == pytest.approx(2 / 3)
    assert report["failures"] == 1 and report["valid_draws"] == 10000
    assert report["known_fields"]["E1-PDF"]["unjudged_fields"] == 2
    assert report["ci95"] == [0, 1]
    write(protocol, dict(json.loads(protocol.read_text()), dataset="B"))
    with pytest.raises(ValueError, match="roster"):
        files.score_stage3(tmp_path, files.input_binding(tmp_path), manifest="unused")


def test_nested_conditions_cannot_hide_conflicts():
    raw = json.dumps(dict(row(), conditions={"c_rate": 2})).encode()
    valid, invalid = files._records(raw, {"x"}, ["c_rate"])
    assert not valid and invalid["x"] == [1]
