import pytest
from backend.infrastructure.ingestion.llm_extraction.batch_file import encode
from backend.infrastructure.ingestion.llm_extraction.dual_evidence import verify
from backend.infrastructure.ingestion.llm_extraction.router import Chunk
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord

quote = "NVP delivered a specific capacity of 120 mAh/g at 1 C"
record = MeasurementRecord(
    paper_id="P",
    material_mention="NVP",
    property="specific_capacity",
    value=120,
    unit="mAh/g",
    evidence_quote=quote,
    chunk_id="pdf",
    grounding_status="pass",
)
page = Chunk("P", 1, "text", quote, "pdf")


@pytest.mark.parametrize("index,score", [(1, 2), (2, 1)])
def test_page_binding(index, score):
    result, audit = verify(record, [page], [Chunk("P", index, "text", quote, "child")])
    assert result.grounding_status == "pass" and audit["evidence_score"] == score
    assert audit["page_mismatch"] == (index == 2)
    assert result.c_rate == 1


def test_wrong_paper_or_number():
    with pytest.raises(ValueError):
        verify(record, [page], [Chunk("X", 1, "text", quote, "child")])
    bad = record.model_copy(update={"grounding_status": "fail", "value": 130})
    assert verify(bad, [page], [Chunk("P", 1, "text", quote, "child")])[1]["evidence_score"] == 0


def test_too_large():
    with pytest.raises(ValueError, match="6 MiB"):
        encode(
            {
                "p": dict(
                    model="qwen3.7-plus",
                    enable_thinking=False,
                    max_tokens=1,
                    messages=[
                        dict(
                            content=[
                                dict(
                                    type="image_url",
                                    image_url=dict(
                                        url="data:image/jpeg;base64," + "A" * (6 * 1024**2)
                                    ),
                                )
                            ]
                        )
                    ],
                )
            }
        )
