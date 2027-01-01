import json

import pytest

from backend.infrastructure.ingestion.llm_extraction.client import parse_extraction
from backend.infrastructure.ingestion.llm_extraction.grounding import ground_value, value_in_text
from backend.infrastructure.ingestion.llm_extraction.normalize import normalize_current_density
from backend.infrastructure.ingestion.llm_extraction.router import Chunk
from backend.infrastructure.ingestion.llm_extraction.runner import dedupe_measurements
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord


@pytest.mark.parametrize(
    ("value", "raw", "expected"),
    [
        (20, "0.02 A/g", 20),
        (50, "50 A/g", 50000),
        (2.5, "2.5 A g−1", 2500),
        (1, "1 A/g and 200 mA/g", 1000),
        (1, "1 A/g or 1 mA/g", None),
        (15, "0.2 A/g", None),
        (10, "at 10 mA/g", 10),
        (20, None, 20),
    ],
)
def test_current_uses_paired_units(value, raw, expected):
    assert normalize_current_density(value, raw) == expected


def row(**extra):
    return MeasurementRecord.model_validate(
        dict(
            dict(
                paper_id="P1",
                property="specific_capacity",
                material_mention="A-1",
                value=130,
                unit="mAh/g",
                grounding_status="pass",
            ),
            **extra,
        )
    )


@pytest.mark.parametrize(
    "change",
    [
        {"paper_id": "P2"},
        {"unit": "Ah/g"},
        {"material_mention": "A1"},
        {"material_mention": "a-1"},
        {"formula": "NaMnO2"},
        {"c_rate": 1.005},
    ],
)
def test_dedupe_keeps_distinct_experiments(change):
    first = row(c_rate=1)
    assert dedupe_measurements([first, first.model_copy(update=change)])[1] == 0


def test_dedupe_requires_unique_more_complete_observation():
    for group in (
        [row(c_rate=1), row(cycle_number=30)],
        [row(), row(c_rate=1), row(c_rate=5)],
        [row(material_mention=""), row(material_mention="")],
        [row(), row(c_rate=1, grounding_status="partial")],
    ):
        assert dedupe_measurements(group)[1] == 0


def test_no_free_scale_change():
    assert not value_in_text(130, "0.13 C after 30 cycles")
    assert not value_in_text(130, "0.13 mAh/g")


@pytest.mark.parametrize(
    ("prop", "v", "source", "ok"),
    [
        ("specific_capacity", 130, "capacity of 98 mAh/g after 130 cycles", False),
        ("specific_capacity", 130, "capacity of 0.13 Ah/g at 1 C", True),
        ("specific_capacity", 130, "capacity of 0.13 mAh/g at 1 C", False),
        ("specific_capacity", 130, "capacity of 130 mA g-1", False),
        ("specific_capacity", 130, "capacity of 130–150 mAh/g", False),
        ("specific_capacity", 130, "capacity of 130 mAh $g ^ { - 1 }$", True),
        ("average_voltage", 3.7, "average voltage of 3700 mV", True),
        ("diffusion_coefficient", 1e-10, "coefficient of 1e-14 m2/s", True),
        ("specific_capacity", 130, "capacity of 130.6 mAh/g", False),
    ],
)
def test_quantity_is_bound_to_unit(prop, v, source, ok):
    result = ground_value(v, source, [Chunk("P", 0, "text", source)], property_name=prop)
    assert (result.status == "pass") is ok


def test_fuzzy_quote_cannot_borrow_from_other_sentence():
    quote = "Sample A delivers a reversible discharge capacity of 130 mAh/g at 1 C."
    source = quote.replace("130", "120") + " Sample B delivers 130 mAh/g."
    result = ground_value(
        130, quote, [Chunk("P", 0, "text", source)], property_name="specific_capacity"
    )
    assert result.status != "pass"


def test_table_value_must_match_header():
    table = Chunk("P", 1, "table", "| Cycles | Capacity (mAh/g) |\n| --- | --- |\n| 100 | 120 |")
    for v in (100, 120):
        result = ground_value(v, "| 100 | 120 |", [table], property_name="specific_capacity")
        assert (result.status == "pass") is (v == 120)


def test_invalid_numeric_items_are_isolated():
    good = dict(material_mention="A", property="specific_capacity", value=130, unit="mAh/g")
    bad = [
        dict(good, value="NaN"),
        dict(good, unit=" "),
        dict(good, conditions={"cycle_number": -2}),
        dict(good, conditions={"c_rate": "Infinity"}),
        dict(good, conditions={"voltage_low_V": 4, "voltage_high_V": 2}),
    ]
    result = parse_extraction(json.dumps({"materials": [], "measurements": [good, *bad]}))
    assert result.invalid_items == len(bad)
    assert len(result.extraction.measurements) == 1


@pytest.mark.parametrize(
    ("quote", "text", "value", "ok"),
    [
        ("30 mAh/g", "130 mAh/g was wrong and 30 mAh/g was right", 30, True),
        ("30 mAh/g", "130 mAh/g was measured", 30, False),
        ("130 mAh/g", "100–130 mAh/g. Another sample had 130 mAh/g.", 130, True),
        ("130 mAh/g", "100–130 mAh/g. Another sample had 130.0 mAh/g.", 130, False),
        ("capacity of 124 mAh.g-1", "capacity of 124 mAh.g-1", 124, True),
        ("capacities of 121 and 97 mAh/g", "capacities of 121 and 97 mAh/g", 121, True),
        ("after 121 and 97 mAh/g", "after 121 and 97 mAh/g", 121, False),
    ],
)
def test_quantities_are_local_to_quote(quote, text, value, ok):
    result = ground_value(
        value, quote, [Chunk("P", 0, "text", text)], property_name="specific_capacity"
    )
    assert (result.status == "pass") is ok


def test_structured_text_routes_with_original_identity_and_ignores_visuals(tmp_path):
    import hashlib

    from backend.infrastructure.ingestion.llm_extraction.structured_input import (
        load_structured_inputs,
    )

    rows = []
    for i, extra in enumerate(
        [
            {},
            {"modality": "figure_caption"},
            {"measurement_eligible": False},
            {"numeric_use_allowed": False},
            {"review_flags": ["suspect_numeric_ocr"]},
        ]
    ):
        text = "Sample X delivers 120 mAh/g."
        rows.append(
            dict(
                page_content=text,
                metadata=dict(
                    dict(
                        paper_id="P",
                        modality="text",
                        normalized_text=text,
                        review_flags=[],
                        chunk_id=f"structured:{i}",
                        parent_id="parent",
                        chunk_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    ),
                    **extra,
                ),
            )
        )
    path = tmp_path / "chunk_preview.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = dict(
        transform="structured_v1",
        papers={"P": 5},
        chunks=5,
        artifacts_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    [paper] = load_structured_inputs(tmp_path, {"P"})
    assert [c.chunk_id for c in paper.structured_chunks] == ["structured:0"]
    with pytest.raises(ValueError):
        load_structured_inputs(tmp_path, {"missing"})
    path.write_text("")
    with pytest.raises(ValueError):
        load_structured_inputs(tmp_path, {"P"})


def test_space_before_punctuation_does_not_change_quantity_or_decimal():
    chunk = Chunk("P", 0, "text", "Capacity: 130 mAh/g, after cycling.")
    for quote, expected in [
        ("Capacity : 130 mAh/g , after cycling.", True),
        ("Capacity : 13 0 mAh/g , after cycling.", False),
    ]:
        result = ground_value(130, quote, [chunk], property_name="specific_capacity")
        assert (result.status == "pass") is expected


def test_structured_runner_binds_child_without_reading_parent_or_calling_model():
    import asyncio

    from backend.infrastructure.ingestion.llm_extraction.runner import (
        ChunkExtraction,
        ExtractionRunner,
        ExtractionSettings,
        PaperInput,
    )

    class Local(ExtractionRunner):
        async def _call(self, context, batch):
            assert len(batch.chunks) == 1
            return ChunkExtraction.model_validate(
                {
                    "measurements": [
                        {
                            "property": "specific_capacity",
                            "unit": "mAh/g",
                            "material_mention": "Z",
                            "value": 120,
                            "evidence_quote": "Z delivers 120 mAh/g",
                        }
                    ]
                }
            )

    runner = Local(None, ExtractionSettings(_env_file=None))
    chunk = Chunk("P", 0, "text", "Z delivers 120 mAh/g", source_id="child:1")
    paper = PaperInput("P", "", structured_chunks=(chunk,))
    [measurement] = asyncio.run(runner.extract_paper(paper)).measurements
    assert measurement.chunk_id == "child:1" and measurement.grounding_status == "pass"
    with pytest.raises(ValueError):
        asyncio.run(runner.extract_paper(PaperInput("Q", "", structured_chunks=(chunk,))))
    assert runner.stats.api_calls == 0
