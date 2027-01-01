import sqlite3

import pytest
from langchain_core.documents import Document

from backend.infrastructure.retrieval.structured_search import expand, fuse, rerank


def test_structured_completeness_is_not_inferred_from_review_flags():
    from backend.infrastructure.retrieval.loader import source_completeness

    metadata = {"source_transform": "structured_v1", "review_flags": []}
    assert source_completeness(metadata) == "not_independently_certified"
    assert "source_completeness" not in metadata
    metadata["source_completeness"] = "known_incomplete"
    assert source_completeness(metadata) == "known_incomplete"
    with pytest.raises(KeyError):
        source_completeness({"source_transform": "exact_character_slice"})


def doc(key, **extra):
    return Document(
        page_content=key,
        metadata={
            "chunk_id": key,
            "image_path": "table.png",
            "paper_id": "a",
            "parent_id": "par",
            "modality": "table",
            "raw_text": "Sample A = 5",
            "source_items": [2],
            "page": 1,
            **extra,
        },
    )


def test_no_row_collapse():
    a, b = doc("row1"), doc("row2")
    assert [d.page_content for d in fuse([[a, b], [b], [b]])] == ["row2", "row1"]
    assert "rrf" not in a.metadata


def test_rerank_never_falls_back():
    with pytest.raises(ValueError):
        rerank("q", [doc("a")], lambda pairs: [float("nan")])
    with pytest.raises(ValueError):
        rerank("q", [doc("a")], lambda pairs: [])
    assert rerank("q", [doc("a"), doc("b")], lambda pairs: [0, 1])[0].page_content == "b"


def test_expansion_has_separate_sources():
    with sqlite3.connect(":memory:") as db:
        db.execute("create table parents(id,paper,kind,raw,items,related)")
        db.execute("insert into parents values ('par','a','table','original table','[2]','[3]')")
        db.execute("create table blocks(paper,item,page,section,raw_json)")
        db.execute(
            """insert into blocks values ('a',2,1,'s','{}'),('a',3,2,'s','{"text":"Fig. 2 reference."}')"""
        )
        expanded = expand(db, [doc("row"), doc("another")])
        assert len(expanded) == 1
        assert (
            "original table" in expanded[0].page_content
            and "Fig. 2 reference." in expanded[0].page_content
        )
        assert expanded[0].metadata["context_pages"] == [1, 2]
        with pytest.raises(ValueError):
            expand(db, [doc("row", paper_id="b")])


def test_citation_ids_do_not_leak_to_related_pages():
    from backend.infrastructure.retrieval.structured_search import source_citations

    common = dict(source_name="Paper", parent_pages=[1], context_pages=[1, 2])
    table = doc("table", table_id="a:table:2", **common)
    panel = doc(
        "fig", modality="figure_caption", figure_group_id="a:figure:3", figure_id="Fig. 4", **common
    )
    t, r1, f, r2 = source_citations([table, panel])
    assert (t.table_id, t.page) == ("a:table:2", 1)
    assert (f.figure_id, f.figure_group_id) == ("Fig. 4", "a:figure:3")
    for r in (r1, r2):
        assert r.page == 2 and r.modality == "text"
        assert not (r.table_id or r.figure_group_id or r.figure_id)


def test_window_and_rate_mentions_keep_units_and_never_join_between_parents():
    from backend.infrastructure.retrieval.structured_search import condition_mentions

    wanted = condition_mentions("between 2 and 4.5 V at 1C after 100 cycles")
    assert len(wanted) == 3
    assert wanted == condition_mentions("2–4.5 V, 1 C, 100 cycles")
    assert not wanted <= condition_mentions("2–4.5 V and 10 C after 100 cycles")
    assert condition_mentions("20 mA/g") != condition_mentions("20 mAh/g")


def test_budget_keeps_direct_sentences_and_only_cites_included_pages():
    import json

    with sqlite3.connect(":memory:") as db:
        db.execute("create table parents(id,paper,kind,raw,items,related)")
        db.execute("create table blocks(paper,item,page,section,raw_json)")
        docs = []
        for i in [1, 2]:
            core = f"NVP/C retained {91 + i}% after 500 cycles at 5 C."
            raw = "An irrelevant preface. " * 40 + core
            db.execute(
                "insert into parents values (?,?,?,?,?,?)",
                (str(i), "a", "text", raw, json.dumps([i]), "[]"),
            )
            db.execute(
                "insert into blocks values (?,?,?,?,?)",
                ("a", i, i, "Results", json.dumps(dict(text=raw, type="text"))),
            )
            docs.append(
                doc(str(i), parent_id=str(i), modality="text", source_items=[i], raw_text=raw)
            )
        db.execute(
            "insert into blocks values ('a',3,4,'Methods',?)",
            (json.dumps({"type": "text", "text": "NVP/C was tested at 1 C for 500 cycles."}),),
        )
        hits = expand(
            db, docs, query="sample NVP/C at 5 C after 500 cycles", budget=210, length=len
        )
        assert len(hits) == 2 and sum(len(d.page_content) for d in hits) <= 210
        assert all(
            "500 cycles at 5 C." in d.page_content and 4 not in d.metadata["context_pages"]
            for d in hits
        )
        assert all(d.metadata["condition_mentions"] == "co_present" for d in hits)


def test_related_conditions_require_sample_and_no_contradiction():
    from backend.infrastructure.retrieval import structured_search as search

    query = "NVP/C 在 5 C 下循环 500 次"
    assert search.compatible_context(query, "NVP/C was cycled at 5 C for 500 cycles.")
    for other in [
        "NVP was tested at 5 C for 500 cycles.",
        "NVP/C-2 after 500 cycles at 5 C.",
        "NVP/C after 500 cycles at 1 C.",
        "NVP/C at 5 C and 1 C after 500 cycles.",
    ]:
        assert not search.compatible_context(query, other)
    assert not search.compatible_context("sample A1 at 1 A/g", "A1 at 5 A/g")


def test_metric_focus_retains_result_over_background():
    from backend.infrastructure.retrieval.structured_search import focus

    text = "The XRD and TEM and CV and EIS of NVP/C were compared. NVP/C retained 83% of capacity after 200 cycles."
    assert "83%" in focus(text, "XRD TEM CV EIS what retention for sample NVP/C?", 60, len)


def test_focus_prefers_answer_bearing_sentence_over_title_keywords():
    from backend.infrastructure.retrieval.structured_search import focus

    text = "XRD TEM microscopy results. NVP/C retained 88% after 500 cycles at 5 C."
    result = focus(
        text,
        "XRD TEM title, sample NVP/C at 5 C after 500 cycles what capacity retention?",
        65,
        len,
    )
    assert "88%" in result and "XRD TEM" not in result


def test_top_hit_is_kept_whole_when_it_fits_half_the_budget():
    with sqlite3.connect(":memory:") as db:
        db.execute("create table parents(id,paper,kind,raw,items,related)")
        db.execute("create table blocks(paper,item,page,section,raw_json)")
        db.execute("insert into blocks values ('a',2,1,'Results','{}')")
        raw = "An introduction. " * 10 + "A second result."
        docs = []
        for i in range(5):
            db.execute("insert into parents values (?, 'a', 'text', ?, '[2]', '[]')", (str(i), raw))
            docs.append(doc(str(i), parent_id=str(i), modality="text", raw_text=raw))
        result = expand(db, docs, budget=400)
        assert result[0].page_content == raw
        assert len(result) == 5


def test_structured_mode_opt_in_keeps_graph_and_excludes_visual_numbers(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from backend.config.settings import AppSettings
    from backend.infrastructure.research import retrieval as app
    from backend.infrastructure.retrieval import structured_search as search
    from backend.infrastructure.retrieval.runtime import RetrievalRuntimeSettings
    from backend.workflows.research.contracts import RetrievedContext

    settings = AppSettings(
        _env_file=None,
        project_root=tmp_path,
        structured_index_dir="index",
        structured_reranker_dir="model",
    )
    runtime = RetrievalRuntimeSettings.from_app_settings(settings)
    assert runtime.structured_index_dir == tmp_path / "index"
    assert runtime.structured_reranker_dir == tmp_path / "model"
    assert AppSettings(_env_file=None).structured_index_dir is None

    class Search:
        def __init__(self, directory, predict, **kw):
            assert directory == tmp_path / "index" and predict == tmp_path / "model"

        def retrieve(self, **kw):
            return RetrievedContext(
                documents=[
                    Document(page_content="99 mAh/g", metadata={"numeric_use_allowed": False})
                ]
            )

    graph = SimpleNamespace(
        evidence_documents=[Document(page_content="original", metadata=dict(paper_id="P1", page=2))]
    )
    monkeypatch.setattr(search, "LocalReranker", lambda path: path)
    monkeypatch.setattr(search, "StructuredRetrieval", Search)
    monkeypatch.setattr(app, "retrieve_graph_context", lambda *args: graph)
    svc = app.RetrievalService(runtime)
    ctx = svc.retrieve(query="question", plan=SimpleNamespace())
    assert (
        ctx.graph_rag is graph and not ctx.extracted_records and ctx.citations[0].paper_id == "P1"
    )


def test_structured_unavailable_fails_explicitly(tmp_path):
    from backend.config.settings import AppSettings
    from backend.infrastructure.research.retrieval import RetrievalService
    from backend.infrastructure.retrieval.runtime import RetrievalRuntimeSettings

    runtime = RetrievalRuntimeSettings.from_app_settings(
        AppSettings(_env_file=None, project_root=tmp_path, structured_index_dir="missing")
    )
    with pytest.raises(ValueError, match="STRUCTURED_RERANKER_DIR"):
        RetrievalService(runtime).retrieve(query="test", plan=None)


def test_visual_citations_include_bound_image_path():
    from backend.infrastructure.retrieval.structured_search import source_citations

    panel = doc(
        "p",
        source_name="Paper",
        modality="figure_caption",
        figure_group_id="g",
        panel_id="p",
        image_sha256="verified",
        context_pages=[1],
        parent_pages=[1],
    )
    c = source_citations([panel])[0]
    assert c.image_path == "table.png" and c.numeric_use_allowed is False


def test_chinese_material_expansion_preserves_coating_and_condition():
    from backend.infrastructure.retrieval import structured_search as search

    question = "碳包覆磷酸钒钠在 5C 下循环 500 次后的容量保持率"
    text = search.search_query(question)
    assert "NVP/C" in text and "Na3V2(PO4)3/C" in text
    assert search.sample_name(text) == "NVP/C"
    assert search.condition_mentions(text) == search.condition_mentions("5 C, 500 cycles")
    assert search.search_query("NVPF at 5 C") == "NVPF at 5 C"
    assert "NVP/C" not in search.search_query("未碳包覆磷酸钒钠")


def test_structured_token_budget_needs_local_tokenizer(tmp_path):
    from backend.config.settings import AppSettings
    from backend.infrastructure.research.retrieval import RetrievalService
    from backend.infrastructure.retrieval.runtime import RetrievalRuntimeSettings

    settings = AppSettings(
        _env_file=None,
        project_root=tmp_path,
        structured_index_dir="index",
        structured_reranker_dir="model",
        structured_evidence_tokens=512,
    )
    runtime = RetrievalRuntimeSettings.from_app_settings(settings)
    assert runtime.structured_evidence_tokens == 512
    with pytest.raises(ValueError, match="STRUCTURED_TOKENIZER_DIR"):
        _ = RetrievalService(runtime).structured


def test_single_experiment_scope():
    from backend.infrastructure.retrieval.structured_search import metric_sentences

    q = "sample NVP/C full cell 5 C after 500 cycles"
    good = "NVP/C full cell retained 82% after 500 cycles at 5 C."
    assert list(metric_sentences(q, good + " It retained 95% at 1 C.")) == [good]
    for bad in [
        good.replace("full", "half"),
        good.replace("NVP/C", "NVP/C and NVP"),
        good.replace("82%", "82% and 92%"),
        good.replace(" after", ". After"),
        good.replace("5 C", "1 C and 5 C"),
    ]:
        assert not list(metric_sentences(q, bad))


def test_budgeted_visual_never_reintroduces_hidden_caption():
    from backend.infrastructure.retrieval.figures import (
        format_visual_evidence_block,
        summarize_figure_documents,
    )

    d = doc(
        "visible",
        modality="figure_caption",
        core_text="visible",
        figure_group_caption="hidden",
        image_label="hidden",
    )
    assert "hidden" not in format_visual_evidence_block(d)
    assert "hidden" not in str(summarize_figure_documents([d]))


def test_distinct_measurements_from_one_quote():
    from backend.infrastructure.retrieval.citations import append_graph_citations

    docs = [
        doc(
            "same",
            measurement_id=k,
            evidence_id="one",
            publication_id="Publication:a",
            source_name="paper",
            evidence_quote="same quote",
        )
        for k in ("m1", "m2", "m1")
    ]
    assert [c["measurement_id"] for c in append_graph_citations([], docs)] == ["m1", "m2"]


def test_metric_candidate_retains_original_and_high_rate():
    from backend.infrastructure.retrieval.extract import extract_metrics_tool

    raw = "NVP/C delivers 68.8 mAh/g at 50C."
    d = doc(raw, modality="text", metric_candidates=[raw])
    (row,) = extract_metrics_tool([d])
    assert row["max_capacity_mAh_g"] == 68.8 and row["max_c_rate"] == 50
    assert "temperature_c" not in row and row["evidence"] == raw
    d.page_content += " Unrelated capacity of 200 mAh/g."
    assert extract_metrics_tool([d]) == []
