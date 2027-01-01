"""Synthetic end-to-end checks for the second engineering pass."""

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from backend.domain.citation import Citation
from backend.infrastructure.graph.kg_store import write_graph_files
from backend.infrastructure.graph.source_measurements import SourceMeasurementGraphBuilder
from backend.infrastructure.graph.v2_retrieval import graph_v2_retrieve
from backend.infrastructure.ingestion.llm_extraction.runner import dedupe_measurements
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord
from backend.infrastructure.research.planning import PlannerService
from backend.infrastructure.retrieval.citations import build_graph_citations
from backend.infrastructure.tools.recommend import _eligible_rows
from backend.workflows.research.nodes.answer_retry import _conflicting_measurements


def record(quote, **kw):
    return MeasurementRecord(
        **dict(
            dict(
                paper_id="P122",
                material_mention="ABC",
                formula="NaMnO2",
                property="specific_capacity",
                value=110,
                unit="mAh/g",
                chunk_id="c1",
                evidence_quote=quote,
                grounding_status="pass",
                extraction_run_id="r",
            ),
            **kw,
        )
    )


def test_distinct_states_do_not_collapse():
    items = [record(f"{state} ABC yielded 110 mAh/g") for state in ["Aged", "Fresh"]]
    assert dedupe_measurements(items) == (items, 0)


@pytest.fixture
def graph(tmp_path):
    b = SourceMeasurementGraphBuilder(graph_version="test")
    pid = b.add_publication("P122", title="Truncated")
    b.graph.nodes[pid]["title_aliases"] = ["Complete report on layered transition metal cathodes"]
    for i, state in enumerate(["fresh", "aged", "untested"], 1):
        r = record(
            f"{state} ABC yielded {110 + i} mAh/g",
            value=110 + i,
            c_rate=0.2,
            current_density_mA_g=100,
            voltage_low_V=2,
            voltage_high_V=4,
        )
        b.add_source_measurement(r.model_dump(), source_input_sha256="a" * 64, source_line_number=i)
    write_graph_files(b.graph, tmp_path)
    return tmp_path


def test_state_and_protocol_filter_and_citation(graph):
    docs = graph_v2_retrieve(
        'In the paper titled "Complete report on layered transition metal cathodes", '
        "capacity of sample ABC after air aging at C/5 and 0.1 A/g?",
        graph_dir=graph,
    )[0]
    assert [d.metadata["value"] for d in docs] == [112, 113]
    assert docs[0].metadata["sample_state"] == "aged"
    citation = Citation.model_validate(build_graph_citations(docs)[1])
    assert citation.missing_conditions == ["sample_state"]
    assert citation.numeric_use_allowed is False


@pytest.mark.parametrize("protocol", ["C/10", "0.2 A/g", "1.5 至 4 V", "在1C下"])
def test_conflicting_protocol_rejected(graph, protocol):
    assert not graph_v2_retrieve(f"《Truncated》样品 ABC 容量 {protocol}", graph_dir=graph)[0]


def test_protocols_are_not_silently_pooled(graph):
    docs = graph_v2_retrieve("《Truncated》样品 ABC 容量 0.2C versus 1C", graph_dir=graph)[0]
    assert docs and all(d.metadata.get("numeric_use_allowed") is False for d in docs)


def test_scope_for_retry_is_case_sensitive():
    def doc(material, value):
        return Document(
            page_content="measurement",
            metadata=dict(
                paper_id="P", material=material, property="capacity", unit="mAh/g", value=value
            ),
        )

    assert not _conflicting_measurements([doc("x", 1), doc("X", 2)])
    assert _conflicting_measurements([doc("x", 1), doc("x", 2)])


def test_recommendation_honours_evidence_restrictions():
    bad = [
        dict(value=20, **{k: False})
        for k in ("training_eligible", "measurement_eligible", "numeric_use_allowed")
    ]
    assert _eligible_rows(bad + [dict(value=1, grounding_status="fail"), dict(value=2)], None) == [
        dict(value=2)
    ]


def test_planning_ignores_visual_cues_from_title():
    planner = PlannerService(SimpleNamespace(is_configured=lambda _: False))
    query = "《图表和曲线对比》比较样品 ABC 和 D 的容量"
    body = "比较样品 ABC 和 D 的容量"
    scoped = planner.plan(query=query, messages=[]).model_dump()
    plain = planner.plan(query=body, messages=[]).model_dump()
    # Retrieval must retain the publication constraint even when routing ignores its words.
    assert scoped["understanding"]["resolved_query"] == query
    assert scoped["understanding"]["intents"] == (query,)
    assert plain["understanding"]["resolved_query"] == body
    assert plain["understanding"]["intents"] == (body,)
    for plan in (scoped, plain):
        del plan["understanding"]["resolved_query"], plan["understanding"]["intents"]
    assert scoped == plain


def test_explicit_cycle_cap_for_training():
    from backend.infrastructure.ml.dataset import build_table

    rows = [
        record(
            "ABC retained 90%", property="capacity_retention", value=90, unit="%", cycle_number=n
        )
        for n in [100, 101, None]
    ]
    table = build_table(rows, [], property_name="capacity_retention", max_cycle_for_retention=100)
    assert len(table.y) == 1 and table.dropped["outside_cycle_scope"] == 2
    assert len(build_table(rows, [], property_name="capacity_retention").y) == 3


def test_protocol_contrast_does_not_block_ordinary_rewrite():
    from backend.workflows.research.nodes.answer_retry import classify_retry_failure

    docs = [
        Document(
            page_content="test",
            metadata=dict(
                paper_id="P",
                material="A",
                property="capacity",
                value=n,
                unit="mAh/g",
                conditions={"c_rate": n},
            ),
        )
        for n in (1, 2)
    ]
    report = dict(
        judge_mode="llm_judge",
        confidence=0.9,
        unique_sources=1,
        claim_verdicts=[
            dict(verdict="not_supported", failure_type="answer_correctable", evidence_ids=[1])
        ],
    )
    assert classify_retry_failure(report, docs)["retry"]
    docs[1].metadata["conditions"] = {}
    assert not classify_retry_failure(report, docs)["retry"]


def test_title_from_first_heading_preserves_formula_and_rejects_section():
    from backend.infrastructure.ingestion.publication_metadata import first_title

    title = r"Long cycle life of $\mathrm { N a M n O _ { 2 } }$ cathodes for sodium batteries"

    def heading(text, page=0):
        return dict(type="text", text_level=1, text=text, page_idx=page)

    assert (
        first_title([heading(title)])["title"]
        == "Long cycle life of NaMnO2 cathodes for sodium batteries"
    )
    assert first_title([heading("Abstract"), heading(title)]) is None
    assert first_title([heading(title, 2)]) is None
    assert (
        first_title(
            [heading("Institute of chemistry and materials science, department of physics")]
        )
        is None
    )


@pytest.mark.parametrize(
    "extra", ["", " while XYZ delivered 100 mAh/g", " at 2C", " at 3C and 1C", " at 1C, 2C and 3C"]
)
def test_protocol_recovery_requires_one_complete_sentence(extra):
    from backend.infrastructure.ingestion.llm_extraction.protocol import recover_protocol

    quote = "ABC delivered 110 mAh/g"
    text = f"{quote} in the voltage window 2–4 V at 1C after 50 cycles{extra}."
    original = record(quote)
    result = recover_protocol(original, text)
    if extra:
        assert result == original
    else:
        assert (
            result.voltage_low_V,
            result.voltage_high_V,
            result.c_rate,
            result.cycle_number,
        ) == (2, 4, 1, 50)
        assert result.evidence_quote == text
        assert original.voltage_low_V is None
    assert recover_protocol(original, text + " " + text) == original
    assert recover_protocol(original, quote + ". Another sample was tested at 5C.").c_rate is None
    assert recover_protocol(record(quote, c_rate=3), text).voltage_low_V is None


def test_structured_text_respects_sample_state_and_protocol():
    from backend.infrastructure.retrieval.structured_search import (
        compatible_context,
        metric_sentences,
    )

    query = "《Fresh materials》老化后样品 ABC 的容量在 C/5 下是多少？"
    assert compatible_context(query, "Aged ABC delivered 110 mAh/g at 0.2C.")
    assert not compatible_context(query, "Fresh ABC delivered 111 mAh/g at 0.2C.")
    assert not list(metric_sentences(query, "ABC delivered 110 mAh/g at 0.2C."))
    assert not compatible_context(query, "Aged ABC′ delivered 110 mAh/g at 0.2C.")


@pytest.mark.parametrize(
    "prop,value,unit,quote",
    [
        ("specific_capacity", 120, "mAh/g", "ABC delivered 120 mAh/g"),
        ("capacity_retention", 85, "%", "retained 85% after 500 cycles"),
    ],
)
def test_never_borrow_conditions_from_a_second_property(prop, value, unit, quote):
    from backend.infrastructure.ingestion.llm_extraction.protocol import recover_protocol

    text = "ABC delivered 120 mAh/g at 0.2C and retained 85% after 500 cycles."
    row = record(quote, property=prop, value=value, unit=unit)
    assert recover_protocol(row, text) == row


def test_reversed_or_out_of_bounds_window_does_not_backfill():
    from backend.infrastructure.ingestion.llm_extraction.protocol import recover_protocol

    row = record("ABC delivered 110 mAh/g")
    for window in ("4–2 V", "1–15 V"):
        assert (
            recover_protocol(row, f"{row.evidence_quote} in a voltage window of {window}.") == row
        )


def test_numeric_predictions_must_be_finite_and_not_invert_bounds():
    from backend.infrastructure.ml.predictor import PropertyPredictor

    def predict(values):
        models = {
            key: SimpleNamespace(predict=lambda _, v=value: [v])
            for key, value in zip(("p10", "p50", "p90"), values, strict=True)
        }
        return PropertyPredictor(
            dict(columns=["el_Na"], medians={}, models=models), "specific_capacity"
        ).predict(record("ABC delivered 110 mAh/g"))

    assert predict([1, 2, float("nan")]) is None
    result = predict([120, 110, 100])
    assert result.low <= result.value <= result.high


def test_initial_capacity_is_cycle_one_and_unknown_is_context(graph):
    docs = graph_v2_retrieve("《Truncated》样品 ABC 首次放电比容量", graph_dir=graph)[0]
    assert docs and all("cycle_number" in d.metadata.get("missing_conditions", []) for d in docs)
    docs = graph_v2_retrieve(
        "《Truncated》initial discharge specific capacity for sample ABC", graph_dir=graph
    )[0]
    assert docs and all("cycle_number" in d.metadata.get("missing_conditions", []) for d in docs)


def test_additive_is_only_resolved_as_part_of_the_named_sample(tmp_path):
    b = SourceMeasurementGraphBuilder(graph_version="additive")
    b.add_publication("P122", title="Experiment")
    for i, name in enumerate(["ABC", "ABC with 0.3 wt% LiPF6", "ABC with 0.3 wt% LiCl"], 1):
        r = record("The cathode delivered 110 mAh/g", material_mention=name)
        b.add_source_measurement(r.model_dump(), source_input_sha256="a" * 64, source_line_number=i)
    write_graph_files(b.graph, tmp_path)
    for additive, n in [("0.3 wt% LiPF6", 2), ("0.3 wt% LiCl", 3), ("0.5 wt% LiCl", 0)]:
        docs = graph_v2_retrieve(
            f"《Experiment》capacity of sample ABC with {additive} in the electrolyte?",
            graph_dir=tmp_path,
        )[0]
        assert [d.metadata["source_line_number"] for d in docs] == ([n] if n else [])


def test_method_hints_are_paper_scoped_not_measurements():
    from backend.infrastructure.ingestion.llm_extraction.protocol import method_hints

    chunks = [
        dict(
            paper_id="P122",
            page=1,
            chunk_id="one",
            normalized_text="ABC was heated at 100 °C. ABC was cycled in a voltage window of 2–4 V at 1C.",
        ),
        dict(paper_id="P123", page=2, chunk_id="two", normalized_text="ABC was cycled at 25 °C."),
        dict(
            paper_id="P122", page=3, chunk_id="three", normalized_text="ABC-X was cycled at 0.5C."
        ),
    ]
    r = record("ABC delivered 110 mAh/g")
    hints = method_hints(r, chunks, {"voltage_low_V", "temperature_C", "c_rate"})
    assert len(hints) == 1
    assert hints[0]["chunk_id"] == "one"
    assert hints[0]["numeric_use_allowed"] is False
    assert hints[0]["conditions"] == {"voltage_low_V": [2], "c_rate": [1]}
    assert r.c_rate is None and r.voltage_low_V is None


def test_structured_input_protocol_survives_graph_and_duplicate_quote_is_not_expanded(tmp_path):
    import asyncio

    from backend.infrastructure.ingestion.llm_extraction.router import Chunk
    from backend.infrastructure.ingestion.llm_extraction.runner import (
        ChunkExtraction,
        ExtractionRunner,
        ExtractionSettings,
        PaperInput,
    )

    class Frozen(ExtractionRunner):
        async def _call(self, context, batch):
            return ChunkExtraction.model_validate(
                {
                    "measurements": [
                        {
                            "material_mention": "ABC",
                            "value": 110,
                            "unit": "mAh/g",
                            "property": "specific_capacity",
                            "evidence_quote": "ABC delivered 110 mAh/g",
                        }
                    ]
                }
            )

    first = Chunk(
        "P122",
        0,
        "text",
        "ABC delivered 110 mAh/g in the voltage window 2–4 V at 1C after 50 cycles.",
        source_id="page:1",
    )
    second = Chunk("P122", 1, "text", "ABC delivered 110 mAh/g at 2C.", source_id="page:2")
    runner = Frozen(None, ExtractionSettings(_env_file=None, batch_char_budget=75))
    [row] = asyncio.run(
        runner.extract_paper(PaperInput("P122", "", structured_chunks=(first,)))
    ).measurements
    assert row.chunk_id == first.source_id and row.c_rate == 1 and row.cycle_number == 50
    assert row.evidence_quote == first.text
    builder = SourceMeasurementGraphBuilder(graph_version="handoff")
    builder.add_publication("P122", title="Study")
    builder.add_source_measurement(
        row.model_dump(), source_input_sha256="a" * 64, source_line_number=1
    )
    write_graph_files(builder.graph, tmp_path)
    docs = graph_v2_retrieve("《Study》样品 ABC 在1C下循环50次后的容量", graph_dir=tmp_path)[0]
    assert len(docs) == 1 and docs[0].metadata.get("numeric_use_allowed") is not False
    assert docs[0].metadata["chunk_id"] == "page:1"
    assert not graph_v2_retrieve("《Study》样品 ABC 在1C下循环60次后的容量", graph_dir=tmp_path)[0]
    duplicates = asyncio.run(
        runner.extract_paper(PaperInput("P122", "", structured_chunks=(first, second)))
    ).measurements
    assert duplicates and all(r.c_rate is None for r in duplicates)
    assert runner.stats.api_calls == 0


def test_page_check_keeps_measurement_and_text_on_same_child_separate():
    from scripts.check_structured_a import _source_pages_match

    doc = Document(page_content="sample", metadata=dict(
        paper_id="P1", chunk_id="child", context_pages=[5, 6]
    ))
    page = Citation(paper_id="P1", chunk_id="child", page=5)
    linked = Citation(paper_id="P1", chunk_id="child", measurement_id="measurement")
    second = page.model_copy(update={"page": 6})
    assert _source_pages_match(doc, [page, second, linked])
    assert not _source_pages_match(doc, [page, linked.model_copy(update={"page": 6})])
    assert not _source_pages_match(doc, [page, second.model_copy(update={"paper_id": "P2"})])
    assert not _source_pages_match(doc, [page, second, page.model_copy(update={"page": 7})])
