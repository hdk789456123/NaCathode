from decimal import Decimal

import pytest

from backend.infrastructure.ingestion.llm_extraction.dual_evidence import verify
from backend.infrastructure.ingestion.llm_extraction.pdf_layout import PDFLayout, table_cells
from backend.infrastructure.ingestion.llm_extraction.router import Chunk
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord

TABLE = "Table 7\nSample Rs DNa (×10−13 cm2/s)\nAX 1 6.25\nBX 3 7.8"
CAPTION = "(a) Discharge capacity at C/10 and first-cycle efficiency."
BODY = "AX delivered a reversible capacity of 130 mAh/g."


def cells(text):
    def box(i):
        row = text.count("\n", 0, i)
        col = i - text.rfind("\n", 0, i) - 1
        # The final column lies under DNa. Row heights are 10 points.
        x = col + 6 if row >= 2 and col >= 5 else col
        return (x, 100 - row * 10, x + 1, 105 - row * 10)

    return table_cells(text, box)


class Layout:
    def read(self, page, kind):
        if kind == "table":
            return cells(TABLE)
        return [{"tokens": [{"text": "130", "bbox": [1, 2, 3, 4]}], "image_sha256": "a" * 64}]


def evaluate(table=True, text=None, **options):
    quote = "Table 7 ... AX ... 6.25" if table else CAPTION
    r = MeasurementRecord(
        **(
            dict(
                paper_id="P",
                material_mention="AX",
                value=6.25e-13 if table else 130,
                property="diffusion_coefficient" if table else "specific_capacity",
                unit="cm2/s" if table else "mAh/g",
                evidence_quote=quote,
                evidence_page=2,
                c_rate=0.1,
                grounding_status="fail",
                modality="text",
            )
            | options
        )
    )
    page = Chunk("P", 2, "text", text or " ".join(TABLE.split()), "p2")
    return verify(
        r,
        [page],
        [],
        sample_names={"AX", "BX"},
        pdf_v3=True,
        layout=Layout(),
        declared_modality="table" if table else "caption",
    )


def test_header_scale_and_row_are_bound_to_the_original_page():
    r, a = evaluate()
    assert (
        r.grounding_status == "pass"
        and r.modality == "table"
        and a["sample_binding"] == "table_row"
    )
    assert r.table_evidence.column == 3 and r.table_evidence.cell == "6.25"
    assert r.evidence_quote == "AX 1 6.25" and a["model_quote"] != r.evidence_quote
    assert r.c_rate is None and a["unverified_conditions"] == {"c_rate": 0.1}


@pytest.mark.parametrize(
    "bad",
    [
        {"evidence_page": 3},
        {"material_mention": "BX"},
        {"value": 6.25e-12},
        {"evidence_quote": "Table 8 ... AX ... 6.25"},
        {"evidence_quote": "Table 7 ... AX ... 16.25"},
        {"plausibility": "implausible"},
        {"unit": "m2/s"},
    ],
)
def test_never_borrow_a_cell(bad):
    assert evaluate(**bad)[0].grounding_status != "pass"


def test_invalid_header_or_geometry():
    assert cells(TABLE)[0]["value"] == Decimal("6.25e-13")
    assert not cells(TABLE.replace("−13", "13"))
    assert not cells(TABLE.replace("cm2/s", "m2/s"))
    assert not cells(TABLE.replace("BX", "AX"))
    assert not cells(TABLE.replace("6.25", "6.25 × 10−13"))
    assert not table_cells(TABLE, lambda i: (1, 1, 2, 2))


def test_one_power_per_column():
    t = TABLE.replace("×10−13 ", "").replace("6.25", "6.25 × 10−13").replace("7.8", "7.8 × 10−11")
    assert [v["value"] for v in cells(t)] == [Decimal("6.25e-13"), Decimal("7.8e-11")]


@pytest.mark.parametrize(
    "body",
    [
        "",
        BODY.replace("AX", "BX"),
        BODY.replace("130", "130.1"),
        BODY.replace("reversible", "charge"),
        BODY + " " + BODY,
        BODY.replace("delivered", "did not deliver"),
        "AX reached 130 mAh/g, outperforming a reversible capacity of 140 mAh/g.",
    ],
)
def test_ocr_value_and_caption_do_not_verify_a_sample(body):
    r, a = evaluate(False, "Figure 8. " + CAPTION + " " + body)
    assert a["visual_review"]["matches"][0]["bbox"] == [1, 2, 3, 4]
    assert not a["visual_review"]["numeric_use_allowed"]
    assert r.grounding_status != "pass" and not a["evidence_score"]


def test_independent_body_quote_does_not_inherit_caption_conditions():
    r, a = evaluate(False, "Figure 8. " + CAPTION + " " + BODY)
    assert r.grounding_status == "pass" and r.evidence_quote == BODY and r.c_rate is None
    assert a["visual_review"]["panel_label"] == "a" and a["model_quote"] == CAPTION


def test_wrong_source_or_page_rejected(tmp_path):
    src = tmp_path / "paper.pdf"
    src.write_bytes(b"changed")
    layout = PDFLayout(src, "a" * 64)
    for source_id in ["other", f"pdf:{'a' * 64}:page:2"]:
        with pytest.raises(ValueError):
            layout.read(Chunk("P", 2, "text", "", source_id), "table")
