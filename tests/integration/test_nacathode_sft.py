"""Synthetic records only. Never touch the live graph or any evaluation questions."""

import json
from pathlib import Path

import pytest
import yaml

from scripts import prepare_nacathode_sft as sft


def paper(i, pool="reserve"):
    return dict(
        paper_id=str(i),
        pool=pool,
        cluster=str(i),
        pdf_sha256=sft.digest(str(i)),
        title_key=f"title{i}",
        doi_key=f"doi{i}",
    )


@pytest.mark.parametrize("field", ["cluster", "pdf_sha256", "doi_key", "title_key"])
def test_all_aliases_are_excluded_even_when_split_across_pools(field):
    rows = [paper(1, "B"), paper(2), paper(3), paper(4), paper(5, "A"), paper(6, "C")]
    rows[1][field] = rows[0][field]
    assert set(sft.eligible(rows, {"4"})) == {"3"}


def test_sample_values_and_conditions_are_local():
    r = dict(
        property="specific_capacity",
        unit="mAh/g",
        material_mention="NM",
        value=110.5,
        c_rate=0.2,
        cycle_number=300,
    )
    text = "NM exhibits a capacity of 110.5 mAh g⁻¹ at 0.2 C."
    obs = sft.observation(r, text)
    assert obs["c_rate"] == 0.2 and obs["cycle_number"] is None
    assert sft.observation(r, text.replace("NM", "NM-1")) is None
    assert sft.observation(r, text.replace("110.5", "1110.5")) is None
    assert sft.observation(r, text.replace("0.2 C", "5 C")) is None
    assert sft.observation(r, text.replace("110.5", "80-110.5")) is None
    assert sft.observation(r, text + " Also 90 mAh/g.") is None
    assert sft.absent_property(text, r["property"]) == "capacity_retention"
    assert sft.absent_property(text + " Retention is 95%.", r["property"]) is None
    assert sft.locate("A " + text, text.replace("⁻¹", "-1")) == text


def test_bare_percentage_is_not_a_retention_label():
    r = dict(property="capacity_retention", unit="%", material_mention="NM", value=95)
    assert sft.observation(r, "NM shows 95% after 150 cycles.") is None
    assert sft.observation(r, "NM retains 95% of its initial capacity.")["value"] == 95


def test_offline_export_provenance_split_replay_and_config(tmp_path, monkeypatch):
    papers = {str(i): paper(i) for i in range(12)}
    nodes, chunks = tmp_path / "nodes", tmp_path / "chunks"
    with nodes.open("w") as ns, chunks.open("w") as cs:
        for pid, p in papers.items():
            sha = p["pdf_sha256"]
            quote = f"Material NM{pid} delivered 110 mAh/g at 1 C."
            raw = sft.compact(
                dict(
                    paper_id=pid,
                    material_mention=f"NM{pid}",
                    evidence_page=1,
                    evidence_quote=quote,
                    source=sft.SOURCE,
                    chunk_id=f"pdf:{sha}:page:1",
                    property="specific_capacity",
                    value=110,
                    unit="mAh/g",
                    c_rate=1,
                )
            )
            ns.write(
                sft.compact(
                    dict(
                        id=pid,
                        _label="Measurement",
                        paper_id=pid,
                        data_origin="pdf_model",
                        source_record_json=raw,
                        source_record_sha256=sft.digest(raw),
                    )
                )
                + "\n"
            )
            cs.write(
                sft.compact(
                    dict(
                        metadata=dict(
                            paper_id=pid,
                            page=2 if pid == "0" else 1,
                            source_sha256=sha,
                            chunk_id=pid,
                        ),
                        page_content=quote,
                    )
                )
                + "\n"
            )
    monkeypatch.setattr(sft, "sources", lambda: (papers, nodes, chunks, {}))
    dest = tmp_path / "candidates"
    assert sft.build(dest) == sft.verify(dest)
    splits = json.loads((dest / "split_manifest.json").read_text())
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"] + splits["val"]) == set(papers) - {"0"}
    config = yaml.safe_load(
        (Path(__file__).parents[2] / "training/lora/config_qwen3_4b.yaml").read_text()
    )
    assert sft.ROOT / config["dataset_dir"] == sft.DEFAULT
    info = json.loads((dest / "dataset_info.json").read_text())
    for field, name in [("dataset", "train"), ("eval_dataset", "val")]:
        file = dest / info[config[field]]["file_name"]
        lines = file.read_text().splitlines()
        meta = (dest / f"{name}.sources.jsonl").read_text().splitlines()
        for line, source in zip(lines, meta, strict=True):
            assert sft.digest(line) == json.loads(source)["sha256"]
            assert set(json.loads(line)) == {"messages"}
    with pytest.raises(ValueError, match="overwrite"):
        sft.build(dest)
    (dest / "train.jsonl").write_text("tampered\n")
    with pytest.raises(ValueError, match="mismatch"):
        sft.verify(dest)
