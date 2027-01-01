import re

import pytest

from backend.infrastructure.ingestion.structured_corpus import (
    Budget,
    chunks,
    figure_groups,
    normalize,
    refs,
    table_lines,
)


def test_clean_keeps_scientific_identity():
    assert normalize("Na<sub>3</sub> 125 mAh g−1") == "Na3 125 mAh/g"
    assert "MnPO4" not in normalize("MnPO coating")
    assert "1" in normalize("mAh $g^{-1}$ <sup>1</sup>")
    assert normalize("Na<sup>+</sup>") == "Na+"


def test_math_quantity_overlap_and_limit():
    s = "A sample. More tests. $a + b + c$ measured 20 mA/g. Next result. " + " More data." * 12
    parts = list(chunks(s, Budget(len, 32, 44, 12, 110)))
    assert len(parts) > 2
    assert any("$a + b + c$" in s[a:b] for a, b in parts)
    assert any("20 mA/g" in s[a:b] for a, b in parts)
    assert all(b - a <= 44 and s[a:b].count("$") % 2 == 0 for a, b in parts)
    assert all(a <= b for (_, b), (a, _) in zip(parts, parts[1:], strict=False))
    assert any(a < b for (_, b), (a, _) in zip(parts, parts[1:], strict=False))
    assert parts[0][0] == 0 and parts[-1][1] == len(s)
    with pytest.raises(ValueError):
        list(chunks("$" + "z " * 99 + "$", Budget(len, 32, 44, 12, 110)))


def test_table_keeps_headers_and_units():
    raw = '<table><tr><th rowspan="2">Sample</th><th colspan="2">Performance</th></tr><tr><th>Rate</th><th>Capacity (mAh/g)</th></tr><tr><td>A</td><td>1 C</td><td>100</td></tr><tr><td>B</td><td>2 C</td><td>90</td></tr></table>'
    lines = table_lines(raw)
    assert len(lines) == 3
    assert all("Capacity (mAh/g)" in line and "Performance" in line for line in lines)
    assert re.search(r"Sample\s*=\s*B", lines[2]) and "90" in lines[2] and "100" not in lines[2]


def test_figures_and_panels():
    data = [
        {"type": "chart", "page_idx": 0, "chart_caption": [cap]}
        for cap in ("(a)", "Fig. 2. test", "(a)", "Fig. 3. z", "")
    ]
    assert list(figure_groups(data)) == [[0, 1], [2, 3], [4]]
    assert refs("Fig. 7e and Fig. S2, Table 1") == {"fig:7", "fig:s2", "table:1"}
    assert "fig:7" not in refs("Fig. 71")


def test_snapshot_links_and_integrity(tmp_path):
    import json
    import sqlite3

    from backend.infrastructure.ingestion.structured_corpus import build_snapshot, file_sha
    from backend.infrastructure.retrieval.bound_hybrid_index import validate_corpus

    md = tmp_path / "full.md"
    md.write_text("Results\nSee Fig. 2. Sample delivered 120 mAh g−1.\nFig. 2. Cycling.")
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"source")
    image = tmp_path / "i.jpg"
    image.write_bytes(b"pixels")
    items = [
        dict(type="text", text="Results", text_level=1),
        dict(type="text", text="See Fig. 2. Sample delivered 120 mAh g−1."),
        dict(type="chart", chart_caption=["Fig. 2. Cycling."], img_path="i.jpg"),
        dict(type="equation", text="$$a+b$$"),
        dict(type="equation", text="$$" + "x+" * 500 + "y$$"),
    ]
    for it in items:
        it["page_idx"] = 0
    (tmp_path / "a_content_list.json").write_text(json.dumps(items))
    r = dict(
        paper_id="X1",
        screen_label="cathode_research",
        md_path=str(md),
        paths=[str(pdf)],
        sha256=file_sha(pdf),
        parse_status="done",
        title="X",
    )
    out = tmp_path / "snapshot"
    build_snapshot([r], out, Budget(len))
    manifest, path = validate_corpus(out)
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    assert manifest["indexed_papers"] == 1
    fig = next(x for x in rows if x["metadata"]["modality"] == "figure_caption")
    assert "120 mAh/g" in fig["page_content"]
    assert "120" not in fig["metadata"]["raw_text"]
    assert fig["metadata"]["related_items"] == [1]
    assert any("$$a+b$$" in x["page_content"] for x in rows)
    with sqlite3.connect(out / "parents.sqlite3") as db:
        locator = next(x for x in rows if x["metadata"].get("locator_only"))
        meta = locator["metadata"]
        assert not meta["numeric_use_allowed"] and "oversized_equation" in meta["review_flags"]
        assert "x+" not in locator["page_content"]
        assert db.execute("select raw from parents where id=?", (meta["parent_id"],)).fetchone()[0] == items[-1]["text"]
        assert db.execute("select count(*) from parents").fetchone()[0] >= 3
    with pytest.raises(FileExistsError):
        build_snapshot([r], out, Budget(len))
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA"):
        validate_corpus(out)


def test_merged_groups_and_empty_cell():
    lines = table_lines(
        '<table><tr><td colspan="2">Calculated</td><td colspan="2">Measured</td></tr><tr><td>Na</td><td>Cu</td><td>Na</td><td>Cu</td></tr><tr><td>1</td><td></td><td>2</td><td>3</td></tr></table>'
    )
    assert len(lines) == 2 and "Measured | Na = 2" in lines[1]
    assert "Calculated | Cu = ∅" in lines[1]


def test_restore_only_split_negative_exponent():
    assert normalize(r"20 $\mathbf { m A } \ : g ^ { - }$ <sup>1</sup>") == "20 mA/g"
    assert normalize("120 mAh $g ^ { - }$ <sup>1</sup>") == "120 mAh/g"
    assert normalize("mAh $g^{-1}$ <sup>1</sup>").endswith(" 1")
    assert normalize("123 <sup>1</sup>") == "123 1"


def test_repeated_markdown_is_located_by_item_not_first_match():
    from backend.infrastructure.ingestion.structured_corpus import markdown_offsets

    items = [
        {"type": "text", "text": "Results"},
        {"type": "table", "table_caption": ["Before", "After"], "table_body": "<table/>"},
        {"type": "text", "text": "Results"},
    ]
    md = "Results\nBefore\n<table/>\nAfter\nResults"
    positions = markdown_offsets(items, md)
    assert positions[0] == [("/text", 0)]
    assert positions[-1] == [("/text", md.rfind("Results"))]
    assert dict(positions[1])["/table_caption/1"] == md.index("After")
    assert markdown_offsets(items[:1], md) == [[("/text", -1)]]


def test_panel_letters_do_not_match_image_paths_or_prose():
    from backend.infrastructure.ingestion.structured_corpus import markdown_offsets

    panel = {"type": "image", "image_caption": ["a"]}
    md = "data\n![](a.jpg)\na\n![](b.jpg)\na\n"
    positions = markdown_offsets([panel, panel], md)
    assert [p[0][1] for p in positions] == [md.index("\na\n") + 1, md.rindex("\na\n") + 1]
    assert markdown_offsets([panel], "![](a.jpg)") == [[("/image_caption/0", -1)]]


def test_clean_window_and_preserve_ambiguous_decimal():
    assert normalize("2.0 – 4.3 V") == "2.0–4.3 V"
    assert normalize("0. 5 C") == "0. 5 C"
    assert normalize("mA h g⁻¹") == "mAh/g"
    assert normalize("Na<sub>3</sub>V<sub>2</sub>(PO<sub>4</sub>)<sub>3</sub>") == "Na3V2(PO4)3"


def test_origin_requires_explicit_signals():
    from backend.infrastructure.ingestion.structured_evidence import row_origin

    headers = ["sample", "Ref."]
    assert row_origin(headers, ["X", "this work"], "review") == "review"
    assert row_origin(headers, ["X", "[25]"], "cathode_research") == "other_work"
    assert row_origin(headers, ["X", "this work"], "cathode_research") == "this_work_candidate"
    assert row_origin(headers, ["X", "∅"], "cathode_research") == "unresolved"
    assert row_origin(["sample"], ["control"], "cathode_research") == "control_candidate"


def test_priority_is_not_an_automatic_visual_measurement():
    from backend.infrastructure.ingestion.structured_evidence import figure_priority

    assert figure_priority("Figure 3 SEM and rate capability")[0] == "P0"
    assert figure_priority("XRD diffraction")[0] == "P1"
    assert figure_priority("publisher logo")[0] == "P2"
    assert figure_priority("Table 3. capacity")[1] == ["image_table"]
    assert figure_priority("(a)")[0] == "review"


@pytest.mark.asyncio
async def test_selected_panel_rejects_changed_image_and_excludes_observation(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from backend.infrastructure.ingestion.llm_extraction.figures import FigureRecord
    from backend.infrastructure.ingestion.retrieval_corpus import file_sha
    from backend.infrastructure.ingestion.structured_evidence import describe_panel

    img = tmp_path / "panel.jpg"
    img.write_bytes(b"pixels")
    panel = dict(
        panel_id="A:panel:0",
        paper_id="A",
        figure_id="Fig. 1",
        caption="cycle life",
        image_path=str(img),
        image_sha256=file_sha(img),
        action="vlm_review",
    )
    record = FigureRecord.model_validate(
        {
            **panel,
            "description": {
                "figure_type": "cycling",
                "observations": [{"text": "98% retained", "value": 98}],
            },
            "model": "stub",
        }
    )
    model = SimpleNamespace(describe=AsyncMock(return_value=record))
    out = await describe_panel(panel, model)
    assert not out["numeric_use_allowed"] and not out["measurement_eligible"]
    assert "98" not in out["description"]
    img.write_bytes(b"other")
    with pytest.raises(ValueError, match="image changed"):
        await describe_panel(panel, model)
    model.describe.assert_awaited_once()


def test_layout_ocr_cannot_promote_numbers_or_accept_flat_text(tmp_path):
    from backend.infrastructure.ingestion.retrieval_corpus import file_sha
    from backend.infrastructure.ingestion.structured_visual_review import recover_image_table

    image = tmp_path / "img.png"
    image.write_bytes(b"pixels")
    panel = dict(
        action="ocr_review", panel_id="test", image_path=str(image), image_sha256=file_sha(image)
    )
    with pytest.raises(ValueError, match="no parseable"):
        recover_image_table(panel, lambda _: "Cathode, 12.5")
    result = recover_image_table(
        panel, lambda _: "<table><tr><th>Rate</th></tr><tr><td>1C</td></tr></table>"
    )
    assert result["structure"]["rows"] == [["1C"]]
    assert not result["measurement_eligible"] and not result["numeric_use_allowed"]


def test_reviewed_panel_is_bound_to_source_and_excludes_measurements(tmp_path):
    from backend.infrastructure.ingestion.retrieval_corpus import file_sha
    from scripts.structured_panel_index import panel_document

    image = tmp_path / "chart.jpg"
    image.write_bytes(b"original")
    panel = dict(
        group_id="g",
        panel_id="p",
        paper_id="a",
        image_path=str(image),
        image_sha256=file_sha(image),
        action="vlm_review",
    )
    note = dict(
        panel_id="p",
        image_sha256=panel["image_sha256"],
        source="local_visual_inspection",
        description="Overlapping traces.",
        numeric_use_allowed=False,
        measurement_eligible=False,
    )
    original = dict(
        page_content="Caption.", metadata=dict(chunk_id="1", paper_id="a", figure_group_id="g")
    )
    result = panel_document(panel, note, original, len)
    assert "Overlapping traces." in result["page_content"] and result["metadata"]["panel_id"] == "p"
    with pytest.raises(ValueError):
        panel_document(panel, dict(note, numeric_use_allowed=True), original, len)
    with pytest.raises(ValueError):
        panel_document(panel, dict(note, image_sha256="changed"), original, len)


def test_document_keeps_back_matter_out_of_search_and_reports_source_gaps(tmp_path):
    import json
    import sqlite3

    from backend.infrastructure.ingestion.structured_corpus import build_snapshot, file_sha

    md = tmp_path / "full.md"
    md.write_text("Results\nMeasured 2 V.\nMeasured 2 V.\n■ REFERENCES\nOld work")
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"paper")
    items = [
        dict(type="text", text=s, page_idx=int(i > 1), text_level=1 if i in (0, 3) else None)
        for i, s in enumerate(
            ["Results", "Measured 2 V.", "Measured 2 V.", "■ REFERENCES", "Old work"]
        )
    ]
    items.append(dict(type="equation", page_idx=1, text="$$x=2$$"))
    (tmp_path / "x_content_list.json").write_text(json.dumps(items))
    r = dict(
        paper_id="X",
        screen_label="cathode_research",
        md_path=str(md),
        paths=[str(pdf)],
        sha256=file_sha(pdf),
        parse_status="done",
    )
    out = tmp_path / "new"
    stats = build_snapshot([r], out, Budget(len))["stats"]
    assert "Old work" not in (out / "chunk_preview.jsonl").read_text()
    assert stats["excluded_text_items"] == 2
    assert stats["unlocated_fields"] == stats["duplicate_text_items"] == 1
    with sqlite3.connect(out / "parents.sqlite3") as db:
        assert db.execute("select count(*) from document_blocks").fetchone()[0] == len(items)
        assert (
            db.execute("select previous_item from document_blocks where item=4").fetchone()[0] == 3
        )


def test_quality_flags_keep_suspect_numbers_and_unknown_glyphs():
    from backend.infrastructure.ingestion import structured_corpus as sc

    assert normalize("25 ° C") == "25 °C"
    assert normalize("12B mAh/g at 0. 5 C") == "12B mAh/g at 0. 5 C"
    assert normalize("Fe³⁺ and Na₃V₂(PO₄)₃") == "Fe3+ and Na3V2(PO4)3"
    assert normalize("1 A g⁻¹") == "1 A/g"
    assert sc.review_flags("12B mAh/g") == ["suspect_numeric_ocr"]
    assert "capacity_review" in sc.review_flags("1280 mAh/g")
    assert "capacity_review" not in sc.review_flags("1280 mA/g")
    assert "unknown_glyph" in sc.review_flags("C�O")
    assert "ambiguous_decimal" in sc.review_flags("0. 5 C")


def test_ligature_repair_is_lexical_and_never_repairs_bonds():
    assert (
        normalize("a\ue09der the speci<sup>\ue103</sup>c capacity") == "after the specific capacity"
    )
    assert normalize("C�O and Na\ue103 and 22.3�") == "C�O and Na\ue103 and 22.3�"


@pytest.mark.parametrize(
    "fact", ["500 cycles", "2.0–4.2 V", "125 mAh g⁻¹", "25 ° C", "5 C", "1000 次循环"]
)
def test_fact_not_split_inside_quantity(fact):
    raw = "x " * 7 + fact + " z" * 22
    pieces = list(chunks(raw, Budget(len, 18, 22, 3, 70)))
    assert any(fact in raw[a:b] for a, b in pieces)
    assert all(len(normalize(raw[a:b])) <= 22 for a, b in pieces)


def test_row_context_requires_explicit_provenance_and_preserves_conflicts():
    from backend.infrastructure.ingestion.structured_evidence import row_origin

    h = ["Material", "Capacity"]
    row = ["NVP/C", "110"]
    assert (
        row_origin(h, row, "cathode_research", caption="Data measured in this work.")
        == "this_work_candidate"
    )
    assert (
        row_origin(h, row, "cathode_research", caption="Literature comparison of cathodes.")
        == "unresolved"
    )
    assert (
        row_origin(h, row, "cathode_research", context=["NVP/C was measured in this study."])
        == "this_work_candidate"
    )
    assert (
        row_origin(h, row, "cathode_research", context=["NVP/C-1 was measured in this study."])
        == "unresolved"
    )
    assert (
        row_origin(h, row, "cathode_research", context=["NVP/C was measured in this study [30]."])
        == "unresolved"
    )
    assert row_origin(h, ["NVP/C [33]", "110"], "cathode_research") == "other_work"
    assert (
        row_origin(["Sample", "Ref."], ["NVP/C [13]", "This work"], "cathode_research")
        == "unresolved"
    )


def test_table_values_use_explicit_units_only():
    from backend.infrastructure.ingestion import structured_corpus as sc

    raw = "<table><tr><th>Material</th><th>Capacity (mAh g⁻¹)</th><th>Cycles</th><th>Rate</th></tr><tr><td>A</td><td>115</td><td>500</td><td>0.1 C</td></tr></table>"
    table = sc.table_structure(raw)
    assert "row_fields" in table
    fields = table["row_fields"][0]
    assert fields[1]["unit"] == "mAh/g" and fields[1]["value"] == "115"
    assert fields[2]["unit"] is None and fields[3]["unit"] == "C"


def test_priority_for_impedance_cv_and_image_table():
    from backend.infrastructure.ingestion.structured_evidence import figure_priority

    assert figure_priority("Fig. 4. CV curves and EIS spectra")[0] == "P1"
    assert figure_priority("Table S2. Capacity")[1] == ["image_table"]


def test_ocr_word_boxes_preserve_an_empty_cell():
    from backend.infrastructure.ingestion import structured_visual_review as vr

    words = [
        (0, 0, 34, 10, "Sample"),
        (100, 0, 30, 10, "Rate"),
        (220, 0, 32, 10, "Cycles"),
        (0, 30, 24, 10, "A&1"),
        (100, 30, 18, 10, "1C"),
        (220, 30, 18, 10, "100"),
        (0, 60, 20, 10, "B"),
        (220, 60, 18, 10, "300"),
    ]
    from backend.infrastructure.ingestion.structured_corpus import table_structure

    result = table_structure(vr.grid_html(words))
    assert result["rows"] == [["A&1", "1C", "100"], ["B", "∅", "300"]]
    with pytest.raises(ValueError):
        vr.grid_html(words[:3])


def test_image_table_in_mineru_goes_to_ocr(tmp_path):
    import json
    import sqlite3

    from backend.infrastructure.ingestion.structured_corpus import build_snapshot, file_sha

    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"source")
    (tmp_path / "t.jpg").write_bytes(b"table")
    md = tmp_path / "full.md"
    md.write_text("Table 1. Results")
    (tmp_path / "a_content_list.json").write_text(
        json.dumps(
            [dict(type="table", img_path="t.jpg", page_idx=0, table_caption=["Table 1. Results"])]
        )
    )
    r = dict(
        paper_id="X",
        screen_label="cathode_research",
        md_path=str(md),
        paths=[str(pdf)],
        sha256=file_sha(pdf),
        parse_status="done",
    )
    out = tmp_path / "snapshot"
    build_snapshot([r], out, Budget(len))
    with sqlite3.connect(out / "parents.sqlite3") as db:
        panels = db.execute("select payload from panels").fetchall()
        assert len(panels) == 1 and json.loads(panels[0][0])["action"] == "ocr_review"


@pytest.mark.asyncio
async def test_selective_vlm_uses_real_message_and_validated_response(tmp_path):
    from backend.infrastructure.ingestion import structured_visual_review as vr
    from backend.infrastructure.ingestion.retrieval_corpus import file_sha

    image = tmp_path / "p.jpg"
    image.write_bytes(b"image")
    panel = dict(
        panel_id="X:panel:1",
        paper_id="X",
        action="vlm_review",
        image_path=str(image),
        image_sha256=file_sha(image),
        caption="Fig. 1. Cycling",
        figure_id="Fig. 1",
    )

    class LocalBackend:
        async def complete(self, messages):
            assert messages[1]["content"][1]["image_url"]["url"].startswith(
                "data:image/jpeg;base64,"
            )
            return (
                '{"figure_type":"cycling","series":["NVP/C"],"observations":[{"text":"95%", "value":95}]}',
                {},
            )

    note = await vr.describe_selected(panel, backend=LocalBackend(), model="offline")
    assert "NVP/C" in note["description"] and "95" not in note["description"]
    assert not note["numeric_use_allowed"]

    class RateLimited:
        calls = 0

        async def complete(self, messages):
            self.calls += 1
            raise RuntimeError("429")

    backend = RateLimited()
    with pytest.raises(RuntimeError, match="429"):
        await vr.describe_selected(panel, backend=backend, model="offline")
    assert backend.calls == 1


def test_visual_review_selection_is_explicit_and_offline_by_default(tmp_path):
    from scripts import structured_visual_review as review

    args = review.parser().parse_args([str(tmp_path), "X:panel:3", str(tmp_path / "result.jsonl")])
    assert args.action == "inspect"
    with pytest.raises(ValueError, match="not eligible"):
        review.validate_choice({"action": "caption_review"}, "vlm")
    with pytest.raises(ValueError, match="not eligible"):
        review.validate_choice({"action": "vlm_review"}, "ocr")


def test_review_numeric_alignment_preserves_locations():
    from backend.infrastructure.ingestion.structured_visual_review import numeric_crosscheck

    words = [(10, 0, 4, 10, "2.5"), (20, 0, 4, 10, "7"), (10, 20, 4, 10, "2.5")]
    result = numeric_crosscheck([["2.5", "7"], ["2.5", "-7"]], words)
    assert [x["status"] for x in result] == ["ambiguous", "unique_token", "ambiguous", "missing"]
    assert result[1]["bbox"] == [20, 0, 4, 10]
    assert not any(x["measurement_eligible"] for x in result)


def test_transcription_exact_binding():
    import hashlib

    from backend.infrastructure.ingestion.structured_evidence import reviewed_text, table_method

    review = dict(pdf_sha256="pdf", before="1. 5", after="1.5", pages=[3])
    records = {hashlib.sha256(b"raw").hexdigest(): review}
    assert reviewed_text("raw", "1. 5", "pdf", records) == ("1.5", review)
    assert reviewed_text("raw", "1. 5", "wrong", records) == ("1. 5", None)
    assert reviewed_text("other", "1. 5", "pdf", records) == ("1. 5", None)
    assert table_method("Bader charge", []) == "charge_analysis"
    assert table_method("", ["Sample", "Capacity"]) == "unresolved"


def test_missing_image_is_explicit_and_opt_in(tmp_path):
    import json

    from backend.infrastructure.ingestion.structured_corpus import build_snapshot, file_sha

    md = tmp_path / "full.md"
    md.write_text("Fig. 2. Cycling performance.")
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"pdf")
    source = tmp_path / "paper_content_list.json"
    item = dict(type="image", image_caption=[md.read_text()], page_idx=0, img_path="missing.jpg")
    source.write_text(json.dumps([item]))
    r = dict(paper_id="X", screen_label="review", md_path=str(md), paths=[str(pdf)],
             sha256=file_sha(pdf), parse_status="done")
    with pytest.raises(ValueError, match="missing image"):
        build_snapshot([r], tmp_path / "strict", Budget(len))
    r["allow_missing_images"] = True
    out = tmp_path / "partial"
    report = build_snapshot([r], out, Budget(len))
    assert report["stats"]["missing_image_files"] == 1
    row = json.loads((out / "chunk_preview.jsonl").read_text())
    assert row["metadata"]["image_paths"] == []
    assert "missing_image" in row["metadata"]["review_flags"]
    assert not row["metadata"]["numeric_use_allowed"]
    item["img_path"] = "../outside.jpg"
    source.write_text(json.dumps([item]))
    with pytest.raises(ValueError, match="external image"):
        build_snapshot([r], tmp_path / "outside", Budget(len))
