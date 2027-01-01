import hashlib
import json

import pytest

from backend.infrastructure.ingestion.llm_extraction import runner as r
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord
from backend.infrastructure.ingestion.llm_extraction.structured_input import load_structured_inputs


def snapshot(tmp_path, items):
    rows = []
    for i, (section, text, modality, flags) in enumerate(items):
        meta = dict(
            paper_id="P1",
            chunk_id=f"k{i}",
            parent_id="p",
            source_name="Title of paper",
            section=section,
            page=1,
            normalized_text=text,
            review_flags=flags,
            modality=modality,
            chunk_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        if modality != "text":
            meta.update(measurement_eligible=False, numeric_use_allowed=False)
        rows.append(json.dumps(dict(page_content=text, metadata=meta)))
    path = tmp_path / "chunk_preview.jsonl"
    path.write_text("\n".join(rows))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            dict(
                transform="structured_v1",
                papers={"P1": len(rows)},
                chunks=len(rows),
                artifacts_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
            )
        )
    )


def test_bound_context_does_not_change_input_or_expose_caption_values(tmp_path):
    snapshot(
        tmp_path,
        [
            ("A B S T R A C T", "A B S T R A C T\nStudy of layered cathodes.", "text", []),
            ("Synthesis", "We synthesized NaNiO2 (NNO).", "text", []),
            ("Results", "NNO@FeO retained 80% after 60 cycles at 1C.", "text", []),
            ("Fig. 2", "NNO@FeO2 gave 999 mAh/g", "figure_caption", []),
            ("Methods", "NNO@FeO was cycled at 1C within 2–4 V.", "text", []),
            ("Methods", "NNO@FeO was cycled within 1–5 V.", "text", ["bad"]),
        ],
    )
    (old,) = load_structured_inputs(tmp_path, {"P1"})
    (new,) = load_structured_inputs(tmp_path, {"P1"}, enrich=True)
    assert old.structured_chunks == new.structured_chunks
    assert old.title == "" and new.title == "Title of paper"
    route = r.route_input(new)
    msg = r.build_user_prompt(route.context, r.Batch("P1", route.chunks))
    before, body = msg.split("\nINPUT:\n")
    assert "Study of layered cathodes." in before and "NNO = NaNiO2" in before
    assert "NNO@FeO2" in before and "999" not in msg and "1–5 V" not in msg
    assert "NNO@FeO2" not in body and "NaNiO2" not in body
    assert "2–4 V" in before and "retention" in before


def test_conflicting_definitions_are_not_resolved_by_first_hit(tmp_path):
    snapshot(
        tmp_path,
        [
            ("Synthesis", "NaNiO2 (NX) and NaMnO2 (NX)", "text", []),
            ("Results", "NX delivered 121 mAh/g.", "text", []),
        ],
    )
    (new,) = load_structured_inputs(tmp_path, {"P1"}, enrich=True)
    assert "NX" not in r.route_input(new).context.abbreviations


def record(**changes):
    values = dict(
        paper_id="P1",
        chunk_id="k0",
        material_mention="CAT",
        property="capacity_retention",
        value=82,
        unit="%",
        c_rate=1,
        cycle_number=50,
        grounding_status="pass",
        evidence_quote="CAT retained 82% (105 mAh/g) at 1C after 50 cycles.",
    )
    return MeasurementRecord(**{**values, **changes})


def test_pair_rescue_preserves_source_and_does_not_duplicate(tmp_path):
    from backend.infrastructure.ingestion.llm_extraction.structured_context import companions

    a = record()
    c = r.Chunk("P1", 0, "text", a.evidence_quote, "k0")
    (b,) = companions([a], [c])
    assert (b.property, b.value, b.unit, b.cycle_number) == ("specific_capacity", 105, "mAh/g", 50)
    assert b.evidence_quote == a.evidence_quote and b.chunk_id == "k0"
    assert companions([a, b], [c]) == []
    assert companions([a], [c, r.Chunk("P1", 1, "text", c.text, "k1")]) == []


@pytest.mark.parametrize(
    "change",
    [
        dict(value=81),
        dict(c_rate=2),
        dict(material_mention="CA"),
        dict(paper_id="other"),
        dict(grounding_status="partial"),
        dict(evidence_quote="CAT retained 82% (105 mAh/g) at 1C and 2C."),
        dict(evidence_quote="CAT charge capacity retained 82% (105 mAh/g) after 50 cycles."),
        dict(evidence_quote="CAT and DOG retained 82% (105 mAh/g) at 1C after 50 cycles."),
    ],
)
def test_ambiguous_pair_kept_out(change):
    from backend.infrastructure.ingestion.llm_extraction.structured_context import companions

    a = record(**change)
    assert companions([a], [r.Chunk("P1", 0, "text", a.evidence_quote, "k0")]) == []


def test_review_tracks_method_fields_even_when_model_already_populated_them(tmp_path):
    from backend.infrastructure.ingestion.llm_extraction.structured_context import review_links

    snapshot(
        tmp_path,
        [
            ("Results", record().evidence_quote, "text", []),
            ("Methods", "The cells were cycled within 2–4 V.", "text", []),
            ("Methods", "CAT was cycled at 1C within 2–4 V.", "text", []),
            ("Methods", "CAT was cycled at 2C within 2–4 V.", "text", []),
            ("Methods", "CAT-X was cycled at 1C within 2–4 V.", "text", []),
        ],
    )
    (paper,) = load_structured_inputs(tmp_path, {"P1"}, enrich=True)
    row = record(voltage_low_V=2, voltage_high_V=4)
    before = row.model_dump()
    links = review_links(paper.guidance, [row])
    assert [(x["source_id"], x["scope"]) for x in links] == [
        ("k1", "paper_only"), ("k2", "sample_mentioned"), ("k4", "paper_only")
    ]
    for item in links:
        assert item["numeric_use_allowed"] is False
        assert item["fields"] == {}
        assert item["outside_quote"] == {"voltage_low_V": 2, "voltage_high_V": 4}
    assert row.model_dump() == before
    missing = record()
    hint = review_links(paper.guidance, [missing])[0]
    assert hint["fields"] == {"voltage_low_V": (2,), "voltage_high_V": (4,)}
    assert hint["outside_quote"] == {}
    assert missing.voltage_low_V is None


def test_review_keeps_composite_variants_scoped_and_never_relabels(tmp_path):
    from backend.infrastructure.ingestion.llm_extraction.structured_context import review_links

    snapshot(tmp_path, [
        ("Results", "CAT@FeO retained 82% after 50 cycles at 1C.", "text", []),
        ("Fig. 1", "CAT@FeO2 gave 999 mAh/g.", "figure_caption", []),
    ])
    (p,) = load_structured_inputs(tmp_path, {"P1"}, enrich=True)
    m = record(material_mention="CAT@FeO (1 wt%)")
    (link,) = review_links(p.guidance, [m])
    assert link["variant"] == "CAT@FeO2" and not link["numeric_use_allowed"]
    assert link["source_ids"] == ("k1",)
    assert m.material_mention == "CAT@FeO (1 wt%)"
    with pytest.raises(ValueError, match="different paper"):
        review_links(p.guidance, [record(paper_id="P2")])


@pytest.mark.parametrize("prefix", ["X-", "A and ", "It is not true that ", "fresh "])
def test_pair_rescue_rejects_cropped_sample_and_negation(prefix):
    from backend.infrastructure.ingestion.llm_extraction.structured_context import companions

    row = record()
    chunk = r.Chunk("P1", 0, "text", prefix + row.evidence_quote, "k0")
    assert companions([row], [chunk]) == []


def test_parallel_pairs_are_flagged_without_inventing_sample_assignments(tmp_path):
    from backend.infrastructure.ingestion.llm_extraction.structured_context import parallel_review

    sentence = (
        "CAT aged 7 and 30 days showed retention of 82% (105 mAh/g) and 61% (85 mAh/g), "
        "compared with DOG (75% and 55%, corresponding to 94.0 and 70.5 mAh/g)."
    )
    chunk = r.Chunk("P1", 0, "text", sentence + " Another test gave 36 mAh/g.", "k0")
    ignored = r.Chunk("P1", 1, "caption", sentence, "k1")
    (item,) = parallel_review([chunk, ignored])
    assert item["pairs"] == [[82, 105], [61, 85], [75, 94], [55, 70.5]]
    assert item["quote"] == sentence and item["chunk_id"] == "k0"
    assert not item["numeric_use_allowed"] and "sample" not in item
    result = r.PaperResult("P1", [], [], context_review=[item])
    paths = r.write_run_outputs(tmp_path, [result], {})
    assert json.loads(paths["context_review"].read_text()) == item
    assert paths["grounded"].read_text() == ""


@pytest.mark.parametrize(
    "text",
    [
        "CAT retained 82% (105 mAh/g) at 1C after 50 cycles.",
        "CAT retained 82% and 71%, corresponding to 105 mAh/g.",
        "Efficiency of 82% (105 mAh/g) and 61% (85 mAh/g).",
        "CAT retained 82% (105 Wh/kg) and 61% (85 Wh/kg).",
    ],
)
def test_parallel_review_rejects_unpaired_or_unrelated_values(text):
    from backend.infrastructure.ingestion.llm_extraction.structured_context import parallel_review

    assert parallel_review([r.Chunk("P1", 0, "text", text, "k0")]) == []
