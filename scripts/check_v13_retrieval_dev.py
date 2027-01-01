"""Check the v1.3 A development paths using the local API binding. No model generation."""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from scripts.run_local_demo import _loopback_only


def write(path, payload):
    with path.open("x") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)


def run(graph, out, dev39=False):
    import torch

    from backend.config.containers import Container
    from backend.config.v2_features import V2FeatureSettings
    from backend.infrastructure.ai.chat_models import ChatRole
    from backend.infrastructure.eval import dev_v13 as dev
    from backend.infrastructure.eval.v13_conditions import bind_conditions
    from backend.infrastructure.eval.workflow_protocol import (
        IsolatedAppSettings,
        IsolatedV2Features,
    )
    from backend.infrastructure.retrieval.structured_search import StructuredRetrieval
    from backend.workflows.research.nodes.graph_query import make_graph_query_node

    class StrongText(StructuredRetrieval):
        def __init__(self, text):
            dev.check(not text.candidate_pages and text.hyde is None, "Q2 text-only inputs")
            self.index, self.bm25, self.predict = text.index, text.bm25, text.predict
            self.parents, self.expected = text.parents, text.expected
            self.budget, self.length = text.budget, text.length
            self.candidate_pages, self.hyde = {}, None

        def _channels(self, query, mode):
            return dict(
                dense=self.index.search(query, channel="dense", top_k=30),
                bm25=self.bm25.search(query, top_k=30),
            )

    torch.set_num_threads(2)
    a = dev.sources()
    t = a["P0357"]["title"]
    u = a["P2095"]["title"]
    queries = [
        f"In “{t}”, what capacity retention is reported for sample NCM@3MgO at 0.1C, after 60 cycles?",
        f"In “{u}”, what capacity retention is reported for sample N-HSDC/NVP-HMs-2 at 10C, after 1000 cycles?",
        f"In “{t}”, what is the absolute difference in reported capacity retention for NM between the measurement at 0.1C, after 60 cycles and the measurement at 1C, after 200 cycles?",
    ]
    questions_path = (
        dev.ROOT / "outputs/eval/v1.3/A-reference/dev-A-20261224-011602-177006/questions.json"
    )
    if dev39:
        dev.check(
            dev.sha(questions_path)
            == "e406e31df20bff4b8deb1e90ed9603f48f3d65979fa483c76f3f202b8fd22ddb",
            "A questions",
        )
        questions = dev.read(questions_path)
        queries = list(questions.values())
        dev.check(len(queries) == 39, "A count")
    profile = dev.read(dev.PROFILE)
    features = IsolatedV2Features(
        _env_file=None, graph_query_enabled=False, graph_query_text2cypher=False
    )
    if graph:
        config = V2FeatureSettings()
        dev.check(
            config.neo4j_uri == "bolt://127.0.0.1:27687" and config.graph_query_enabled,
            "local database",
        )
        features = IsolatedV2Features(
            _env_file=None,
            graph_query_enabled=True,
            graph_query_text2cypher=False,
            neo4j_uri=config.neo4j_uri,
            neo4j_user=config.neo4j_user,
            neo4j_password=config.neo4j_password,
        )
    else:
        for k in ("graph", "graph_manifest_sha256", "api_exclusions_sha256"):
            profile.pop(k)
        profile["graph_enabled"] = False
    write(out / "profile.json", profile)
    settings = IsolatedAppSettings(
        _env_file=None,
        api_retrieval_profile=str(out / "profile.json"),
        chat_primary_provider="none",
        chat_fast_provider="none",
        chat_judge_provider="none",
        graph_retrieval_enabled=graph,
        graph_entity_linking_enabled=False,
        graph_entity_resolution_enabled=graph,
        memory_enabled=False,
        hyde_enabled=False,
        mcp_enabled=False,
        llm_judge_enabled=False,
        self_rag_enabled=False,
        crag_enabled=False,
        langsmith_tracing=False,
    )
    c = Container(settings, v2_features=features)
    dev.check(not any(c.chat_model_registry.is_configured(role) for role in ChatRole), "model")
    dev.check(
        c.has_bound_graph == graph
        and (c.graph_query_tool is not None) == graph
        and (c.graph_reader is not None) == graph,
        "graph binding",
    )
    paths = [
        Path(__file__).resolve(),
        dev.PROFILE,
        dev.P0 / "pools.csv",
        *[
            dev.ROOT / ("backend/infrastructure/" + s + ".py")
            for s in (
                "eval/v13_conditions",
                "research/planning",
                "research/retrieval",
                "retrieval/structured_search",
                "tools/graph_tool",
                "tools/record_lookup",
            )
        ],
    ]
    if dev39:
        paths.append(questions_path)
    write(
        out / "protocol.json",
        dict(
            version="v1.3",
            scope="A development retrieval and conditional projection only",
            inputs={str(p.relative_to(dev.ROOT)): dev.sha(p) for p in paths},
            queries=queries,
            mode="dev39" if dev39 else "probe",
            coverage_note="Graph misses recorded separately from path configuration. No generation or reference access in retrieval.",
            command="python -B -m scripts.check_v13_retrieval_dev"
            + (" --graph" if graph else "")
            + (" --dev39" if dev39 else ""),
            binding=c.release_binding,
            graph=graph,
            db=features.neo4j_uri if graph else None,
            external_calls=0,
            generation=False,
            fee_cny=0,
        ),
    )
    structured = c.retrieval_service.structured
    dev.check(bool(structured.candidate_pages) == graph, "graph-derived page expansion")
    if not graph:
        dev.check(c.retrieval_runtime.graph_v2_dir is None and not c.has_bound_graph, "text paths")
        baseline = StrongText(structured)
    result = []
    for i, q in enumerate(queries):
        plan = c.planner_service.plan(query=q, messages=[])
        for name in ["Q5", "Q6"] if graph else ["Q2", "Q4"]:
            start = time.monotonic()
            ctx = (
                baseline.retrieve(query=q)
                if name == "Q2"
                else c.retrieval_service.retrieve(query=q, plan=plan)
            )
            update = make_graph_query_node(c.graph_query_tool)(
                dict(query=q, plan_draft=plan, retrieved_context=ctx)
            )
            ctx = update.get("retrieved_context", ctx)
            docs = ctx.retrieved_by_tool.get("graph_query", [])
            channels = {key: len(d) for key, d in ctx.retrieved_by_tool.items()}
            item = dict(
                group=name,
                position=i,
                question_id=list(questions)[i] if dev39 else None,
                ranked=[
                    dict(
                        paper=d.metadata.get("paper_id"),
                        chunk=d.metadata.get("chunk_id"),
                        page=d.metadata.get("page"),
                    )
                    for d in ctx.retrieved_by_tool["reranked"]
                ],
                graph_query_attempted=bool(update.get("traces")),
                graph_evidence=[
                    dict(
                        paper=d.metadata.get("paper_id"),
                        page=d.metadata.get("page"),
                        measurement=d.metadata.get("measurement_id"),
                    )
                    for d in ctx.graph_rag.evidence_documents
                ]
                if ctx.graph_rag
                else [],
                seconds=time.monotonic() - start,
                plan=plan.task_type.value,
                channels=channels,
                graph_rag=len(ctx.graph_rag.evidence_documents) if ctx.graph_rag else 0,
                text_pages=[
                    dict(
                        paper=d.metadata.get("paper_id"),
                        chunk=d.metadata.get("chunk_id"),
                        pages=d.metadata.get("parent_pages"),
                    )
                    for d in ctx.documents
                    if d.metadata.get("parent_id")
                ],
                sources=[
                    dict(
                        id=d.metadata.get("measurement_id"),
                        paper=d.metadata.get("paper_id"),
                        method=d.metadata.get("graph_query_method"),
                        page=d.metadata.get("page"),
                    )
                    for d in docs
                ],
                projection=bind_conditions(q, docs) if name == "Q6" else None,
            )
            ok = all(channels.get(k) for k in ("dense", "bm25", "rrf", "reranked"))
            if graph:
                ok = (
                    ok
                    and bool(docs)
                    and bool(channels.get("sparse"))
                    and all(
                        s["paper"] in a
                        and s["method"] == "template:source_record_lookup"
                        and s["page"]
                        for s in item["sources"]
                    )
                )
                if name == "Q6":
                    ok = (
                        ok
                        and item["projection"]["status"] == "bound"
                        and item["sources"] == result[-1]["sources"]
                    )
            else:
                ok = (
                    ok
                    and not ctx.graph_rag
                    and not update
                    and not ({"candidate_pages", "graph_query"} & channels.keys())
                )
                ok = ok and (
                    set(channels) == {"dense", "bm25", "rrf", "reranked"}
                    if name == "Q2"
                    else bool(channels.get("sparse"))
                )
            if dev39 and graph:
                item["exact_projection_available"] = (
                    name == "Q6" and item["projection"]["status"] == "bound"
                )
                ok = (
                    all(channels.get(k) for k in ("dense", "sparse", "bm25", "rrf", "reranked"))
                    and (
                        item["graph_query_attempted"]
                        == (plan.task_type.value == "quantitative_query")
                    )
                    and (name == "Q5" or item["sources"] == result[-1]["sources"])
                )
            item["passed"] = bool(ok)
            write(out / f"{i}-{name}.json", item)
            print(i, name, channels, item["graph_rag"], item["passed"], flush=True)
            result.append(item)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--dev39", action="store_true")
    args = parser.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING_V2="false",
        TOKENIZERS_PARALLELISM="false",
        ANONYMIZED_TELEMETRY="False",
    )
    sys.addaudithook(_loopback_only)
    start = time.monotonic()
    out = (Path("outputs/eval/v1.3") / ("Q-retrieval" if args.dev39 else "Q-paths")).resolve() / (
        ("graph-" if args.graph else "text-") + datetime.now().strftime("dev-A-%Y%m%d-%H%M%S-%f")
    )
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    try:
        items = run(args.graph, out, args.dev39)
        passed = all(x["passed"] for x in items)
        write(
            out / "report.json", dict(passed=passed, items=items, seconds=time.monotonic() - start)
        )
        if not passed:
            sys.exit(1)
    except Exception as e:
        write(out / "failed.json", dict(type=type(e).__name__, seconds=time.monotonic() - start))
        raise
