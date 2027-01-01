"""Offline query routing, constraint preservation and corpus-only evidence."""

import sqlite3
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from backend.domain.query_understanding import query_plan, resolve_followup
from backend.infrastructure.retrieval import structured_search as search


@pytest.mark.parametrize(
    ("prior", "current", "required", "excluded"),
    [
        (
            "《Sample paper》NVP/C 在 0.2C 下的比容量是多少？",
            "那它在 1C 下呢？",
            ("《Sample paper》", "NVP/C", "比容量", "1C"),
            ("0.2C", "PBA"),
        ),
        (
            "碳包覆磷酸钒钠循环 500 次后的保持率？",
            "那它在 5C 呢？",
            ("碳包覆磷酸钒钠", "500 次", "保持率", "5C"),
            ("PBA",),
        ),
        (
            "Na3V2(PO4)3 at 1 C specific capacity",
            "What about it at 5C?",
            ("Na3V2(PO4)3", "specific capacity", "5C"),
            ("1 C", "PBA"),
        ),
        ("NVP 在 1C 的比容量", "它的循环保持率呢？", ("NVP", "保持率", "1C"), ("比容量",)),
    ],
)
def test_followup_preserves_user_constraints_only(prior, current, required, excluded):
    history = [
        HumanMessage(content=prior),
        AIMessage(content="PBA delivers 999 mAh/g."),
        HumanMessage(content=current),
    ]
    text = resolve_followup(current, history)
    assert current in text and all(word in text for word in required)
    assert all(word not in text for word in excluded)


@pytest.mark.parametrize(
    ("prior", "current"),
    [
        ("比较 NVP 和 PBA 的容量", "它在 1C 呢？"),
        ("NVP 在 1C 的容量", "那 PBA 在 5C 呢？"),
        ("NVP 在 1C 的容量", "为什么会出现相变？"),
        ("NVP 在 1C 的容量", "那《另一篇论文》呢？"),
        ("样品 A 和样品 B 哪个好？", "它呢？"),
    ],
)
def test_no_ambiguous_or_unrelated_history(prior, current):
    assert resolve_followup(current, [HumanMessage(content=prior)]) == current


def test_parallel_requests_keep_title_sample_bounds_and_units():
    q = "《材料测试》样品 NVP/C 在 5C、500 次循环后，比容量和容量保持率分别是多少？"
    p = query_plan(q)
    assert len(p.intents) == 2
    assert all(all(t in s for t in ["《材料测试》", "NVP/C", "5C", "500 次"]) for s in p.intents)
    assert "保持率" not in p.intents[0] and "比容量" not in p.intents[1]
    assert not p.step_back_query and not p.allow_hyde


def test_distinct_experiments_do_not_swap_constraints():
    q = "《测试》NVP 在 1C 下的比容量；PBA 在 5C 循环 500 次后保持率如何？"
    a, b = query_plan(q).intents
    assert "NVP" in a and "1C" in a and "5C" not in a and "PBA" not in a
    assert "PBA" in b and "500 次" in b and "5C" in b and "NVP" not in b
    assert all("《测试》" in s for s in (a, b))


@pytest.mark.parametrize(
    "q",
    [
        "NVP 比容量是多少？",
        "NVP at 1C after 200 cycles",
        "图 2 的 DOI 是什么？",
        "《Specific capacity at 5C》的作者是谁？",
        "NVP 在 0.2–4.2 V 为什么衰减？",
    ],
)
def test_precision_questions_skip_abstract_expansion(q):
    p = query_plan(q)
    assert not p.allow_hyde and not p.step_back_query


def test_mechanism_expansion_has_a_bounded_scope():
    p = query_plan("为什么层状氧化物会发生容量衰减？")
    assert p.allow_hyde and "层状氧化物" in p.step_back_query and "degradation" in p.step_back_query
    assert not query_plan("PBA").allow_hyde
    assert len(query_plan("NVP 比容量、保持率、电压和库仑效率如何？").intents) <= 3


def test_metrics_before_shared_conditions_and_independent_protocols():
    a, b = query_plan("NVP 比容量和保持率在 5C 循环 500 次后如何？").intents
    assert all("5C" in q and "500 次" in q for q in (a, b))
    assert "保持率" not in a and "比容量" not in b
    q = "NVP 在 1C 下比容量和 PBA 在 5C 下的保持率"
    first, second = query_plan(q).intents
    assert "NVP" in first and "5C" not in first and "PBA" not in first
    assert "PBA" in second and "1C" not in second and "NVP" not in second
    q = "《论文一》NVP 比容量；《论文二》PBA 保持率"
    assert query_plan(q).intents == (q,)


def test_model_can_only_propose_verbatim_subtopics(monkeypatch):
    from backend.infrastructure.research import planning

    registry = SimpleNamespace(is_configured=lambda role: True, get=lambda *a, **k: object())
    proposals = ["孔隙分布", "表面改性"]
    monkeypatch.setattr(
        planning,
        "invoke_structured_observed",
        lambda *a, **k: {
            "intent_phrases": proposals,
            "resolved_query": "PBA at 99C",
            "allow_hyde": True,
            "step_back_query": "invented material",
        },
    )
    q = "《论文一》NVP/C 的孔隙分布和表面改性有哪些特点？"
    planner = planning.PlannerService(registry)
    scope = planner.plan(query=q, messages=[]).understanding
    assert scope.resolved_query == q
    assert not scope.step_back_query and not scope.allow_hyde
    assert scope.intents == (
        "《论文一》 NVP/C 的孔隙分布有哪些特点？",
        "《论文一》 NVP/C 的表面改性有哪些特点？",
    )
    proposals[1] = "PBA at 99C"
    assert planner.plan(query=q, messages=[]).understanding.intents == (q,)


@pytest.fixture
def offline_search(tmp_path, monkeypatch):
    import json

    from backend.infrastructure.eval.workflow_protocol import IsolatedAppSettings
    from backend.infrastructure.research import retrieval
    from backend.infrastructure.research.planning import PlannerService
    from backend.infrastructure.retrieval.runtime import RetrievalRuntimeSettings
    from backend.workflows.research.nodes.retrieve import make_retrieve_node

    observed = SimpleNamespace(generated=[], calls=[], ranked=[], graph=[])
    parent = tmp_path / "parents.sqlite3"
    with sqlite3.connect(parent) as db:
        db.execute("create table parents(id,paper,kind,raw,items,related)")
        db.execute("create table blocks(paper,item,page,section,raw_json)")
        for i in [1, 2, 3]:
            db.execute(
                "insert into parents values ('p',?,'table','source',?,'[]')", (f"P{i}", f"[{i}]")
            )
            db.execute("insert into blocks values (?,?,?,'s','{}')", (f"P{i}", i, i))
    manifest = tmp_path / "corpus.json"
    manifest.write_text(
        json.dumps(
            {
                "transform": "structured_v1",
                "artifacts_sha256": {"parents.sqlite3": search.file_sha(parent)},
            }
        )
    )

    def candidates(text, *, channel="bm25", top_k):
        observed.calls.append((channel, text))
        i = 3 if text == "HYPOTHETICAL" else 2 if "保持率" in text and "比容量" not in text else 1
        return [
            Document(
                page_content=f"actual {i}",
                metadata=dict(
                    chunk_id="same",
                    parent_id="p",
                    paper_id=f"P{i}",
                    page=i,
                    source_name=f"Paper {i}",
                    source_items=[i],
                    raw_text=f"actual {i}",
                    modality="table",
                    table_id=f"T{i}",
                ),
            )
        ]

    def predict(pairs):
        observed.ranked.extend(pairs)
        return [1.0] * len(pairs)

    def fake_hyde(q, settings):
        observed.generated.append(q)
        return "HYPOTHETICAL"

    index = SimpleNamespace(
        contract={
            "corpus_manifest_path": str(manifest),
            "corpus_manifest_sha256": "test",
            "chunk_path": "unused",
        },
        search=candidates,
    )
    monkeypatch.setattr(search, "BoundHybridIndex", lambda directory: index)
    monkeypatch.setattr(search, "load_chunk_documents", lambda _: [])
    monkeypatch.setattr(search, "_BM25Index", lambda *a, **kw: SimpleNamespace(search=candidates))
    monkeypatch.setattr(search, "LocalReranker", lambda _: predict)
    monkeypatch.setattr(retrieval, "expand_query_with_hyde", fake_hyde)
    monkeypatch.setattr(retrieval, "retrieve_graph_context", lambda q, _: observed.graph.append(q))
    monkeypatch.setattr("backend.infrastructure.retrieval.release.require_runtime", lambda _: {})
    runtime = RetrievalRuntimeSettings.from_app_settings(
        IsolatedAppSettings(
            _env_file=None,
            structured_index_dir=tmp_path,
            structured_reranker_dir=tmp_path,
            hyde_enabled=True,
            reranker_enabled=True,
        )
    )
    observed.retriever = retrieval.FormalRetrievalService(runtime)
    observed.planner = PlannerService(SimpleNamespace(is_configured=lambda role: False))

    def run(q, mode="hybrid", rewrite=None):
        plan = observed.planner.plan(query=q, messages=[])
        return make_retrieve_node(observed.retriever)(
            dict(query=q, plan_draft=plan, mode=mode, retrieval_query=rewrite)
        )

    observed.run = run
    return observed


def test_hyde_only_adds_dense_corpus_hits(offline_search):
    spy = offline_search
    q = "为什么层状氧化物会发生容量衰减？"
    result = spy.run(q)
    context = result["retrieved_context"]
    assert spy.generated == [q] and spy.graph == [q]
    normalized = search.search_query(q)
    assert spy.calls == [
        ("dense", normalized),
        ("sparse", normalized),
        ("bm25", normalized),
        ("dense", query_plan(q).step_back_query),
        ("dense", "HYPOTHETICAL"),
    ]
    assert {d.metadata["paper_id"] for d in context.documents} == {"P1", "P3"}
    assert {(c.paper_id, c.page) for c in context.citations} == {("P1", 1), ("P3", 3)}
    assert "HYPOTHETICAL" not in str(context) and "HYPOTHETICAL" not in str(spy.ranked)
    assert {question for question, _ in spy.ranked} == {normalized}
    assert "hyde=true" in result["traces"][-1]["detail"]


@pytest.mark.parametrize(
    "query,mode,rewrite",
    [
        ("为什么层状氧化物会发生容量衰减？", "bm25", None),
        ("为什么层状氧化物会发生容量衰减？", "hybrid", "corrective search"),
        ("为什么层状氧化物在 25°C 下会发生容量衰减？", "dense", None),
        ("为什么层状氧化物在 10 mA/g 下会发生容量衰减？", "hybrid", None),
        ("《Paper》为什么层状氧化物会发生容量衰减？", "dense", None),
        ("为什么层状氧化物会发生容量衰减，出处在哪？", "hybrid", None),
    ],
)
def test_no_extra_branches_on_precise_questions_or_retries(offline_search, query, mode, rewrite):
    spy = offline_search
    spy.run(query, mode, rewrite)
    assert not spy.generated
    assert {q for _, q in spy.calls} == {rewrite or search.search_query(query)}
    assert [c for c, _ in spy.calls] == (
        ["dense", "sparse", "bm25"] if mode == "hybrid" else [mode]
    )


def test_followup_workflow_keeps_one_question_and_independent_evidence(offline_search):
    from backend.application.research_chat.dto import ResearchChatRequest
    from backend.workflows.research.contracts import AnswerDraft, VerificationOutcome
    from backend.workflows.research.graph import ResearchWorkflow
    from backend.workflows.research.nodes.graph_query import GraphQueryResult

    spy = offline_search
    observed = []

    def answer(**kw):
        observed.append(kw["query"])
        return AnswerDraft(text="local", result={"answer": "local"})

    def verify(**kw):
        observed.append(kw["query"])
        return VerificationOutcome(trust_report=None)

    def graph(question):
        observed.append(question)
        return GraphQueryResult(status="empty")

    flow = ResearchWorkflow(
        planner=spy.planner,
        retriever=spy.retriever,
        answerer=SimpleNamespace(answer=answer),
        verifier=SimpleNamespace(verify=verify),
        graph_query_tool=SimpleNamespace(query=graph),
    )
    q = "那它在 5C 分别是多少？"
    state = flow.invoke_state(
        ResearchChatRequest(
            query=q,
            history=[
                {"role": "user", "content": "NVP/C 在 1C 的比容量和保持率？"},
                {"role": "assistant", "content": "PBA 999 mAh/g"},
            ],
        )
    )
    scope = state["plan_draft"].understanding
    assert state["query"] == q
    assert observed == [scope.resolved_query] * 3 and spy.graph == [scope.resolved_query]
    assert len(scope.intents) == 2 and not spy.generated
    assert all(
        "NVP/C" in text and "5C" in text and "PBA" not in text and "1C" not in text
        for _, text in spy.calls
    )
    assert len(spy.calls) == 9
    assert {(c.paper_id, c.page) for c in state["final_answer"].citations} == {("P1", 1), ("P2", 2)}
    assert len(spy.ranked) == 2


def test_formula_is_not_a_voltage_and_short_followups_chain():
    source = "Na3V2(PO4)3 在 0.2C 下的比容量？"
    q = "那5C呢？"
    history = [
        HumanMessage(content=source),
        HumanMessage(content="那1C呢？"),
        HumanMessage(content=q),
    ]
    resolved = resolve_followup(q, history)
    assert "Na3V2(PO4)3" in resolved and "比容量" in resolved
    assert all(x not in resolved.split() for x in ("3V", "0.2C", "1C"))
    assert query_plan("为什么Na3V2(PO4)3的循环性能好？").step_back_query
    assert not query_plan("为什么Na3V2(PO4)3在 3V 时出现相变？").step_back_query


def test_conditioned_intents_in_one_sentence():
    q = "NVP 在 1C 下的比容量和 5C 下的保持率分别是多少？"
    a, b = query_plan(q).intents
    assert "1C" in a and "5C" not in a and "比容量" in a and "保持率" not in a
    assert "5C" in b and "1C" not in b and "保持率" in b and "比容量" not in b
    assert "NVP" in a and "NVP" in b
    assert query_plan("NVP 的容量和容量保持率").intents == ("NVP 的容量", "NVP 的容量保持率")


def test_rate_and_temperature_do_not_override_one_another():
    prior = HumanMessage(content="NVP 在 25°C 和 1C 条件下的比容量？")
    resolved = resolve_followup("它在 5C 呢？", [prior])
    assert "25°C" in resolved and "5C" in resolved and "1C" not in resolved
    assert not query_plan("层状氧化物在室温下为何衰减？").step_back_query
    assert not query_plan("层状氧化物的比容量和保持率").allow_hyde


def test_hyde_generation_fallback_never_votes_twice(offline_search, monkeypatch):
    from backend.infrastructure.research import retrieval

    monkeypatch.setattr(retrieval, "expand_query_with_hyde", lambda query, runtime: query)
    q = "为什么层状氧化物会发生容量衰减？"
    ctx = offline_search.run(q, mode="dense")["retrieved_context"]
    assert "hyde" not in ctx.retrieved_by_tool
    assert [channel for channel, _ in offline_search.calls] == ["dense", "dense"]
    assert len(ctx.documents) == 1


def test_query_scope_survives_local_checkpoint_roundtrip(offline_search):
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    plan = offline_search.planner.plan(
        query="那它在 1C 下呢？", messages=[HumanMessage(content="NVP 在 5C 的比容量和保持率")]
    )
    serde = JsonPlusSerializer()
    restored = serde.loads_typed(serde.dumps_typed(plan))
    assert restored.understanding == plan.understanding
    assert len(restored.understanding.intents) == 2
