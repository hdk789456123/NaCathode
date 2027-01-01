"""Audit the exact-record branch alone against the existing 39 A development targets."""

import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from scripts.run_local_demo import _loopback_only


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def main(out):
    from backend.config.containers import Container
    from backend.config.v2_features import V2FeatureSettings
    from backend.infrastructure.eval import dev_v13 as dev
    from backend.infrastructure.eval.numeric_contract import (
        numeric_record_scores,
        validate_numeric_reference,
    )
    from backend.infrastructure.eval.qa_eval import BenchmarkItem
    from backend.infrastructure.eval.v13_conditions import bind_conditions
    from backend.infrastructure.eval.workflow_protocol import (
        IsolatedAppSettings,
        IsolatedV2Features,
    )
    from backend.infrastructure.tools.record_lookup import UnsupportedTemplateQuery, parse_lookup
    from backend.workflows.research.nodes.graph_query import row_to_document

    begin = time.monotonic()
    a = dev.sources()
    source = dev.P0.parent / "P3/dev/dev.jsonl"
    dev.check(
        dev.sha(source)
        == dev.read(source.with_name("manifest.json"))["files"][source.name]
        == "5ec6ec53ce49c9cd09b2981bc4afe7efe9bfc1a8a7b089f2e990c1d599c4d5f8",
        "A reference",
    )
    questions = {}
    references = {}
    for r in dev.rows(source):
        p = r["provenance"]
        paper = p["paper_id"]
        dev.check(
            r["split"] == "dev"
            and p["pool"] == "A"
            and paper in a
            and r["expected_papers"] == [paper]
            and a[paper]["sha256"] == p["pdf_sha256"]
            and dev.sha(Path(a[paper]["md_path"])) == p["md_sha256"],
            r["id"],
        )
        item = BenchmarkItem.model_validate(r)
        dev.check(not validate_numeric_reference(item)[1], item.id)
        questions[item.id] = item.question
        references[item.id] = item
    dev.check(len(questions) == 39, "count")
    cfg = V2FeatureSettings()
    dev.check(cfg.neo4j_uri == "bolt://127.0.0.1:27687" and cfg.graph_query_enabled, "db")
    features = IsolatedV2Features(
        _env_file=None,
        graph_query_enabled=True,
        graph_query_text2cypher=False,
        neo4j_uri=cfg.neo4j_uri,
        neo4j_user=cfg.neo4j_user,
        neo4j_password=cfg.neo4j_password,
    )
    settings = IsolatedAppSettings(
        _env_file=None,
        api_retrieval_profile="config/retrieval-full.json",
        chat_primary_provider="none",
        chat_fast_provider="none",
        chat_judge_provider="none",
        memory_enabled=False,
        hyde_enabled=False,
        mcp_enabled=False,
        llm_judge_enabled=False,
        self_rag_enabled=False,
        crag_enabled=False,
        langsmith_tracing=False,
    )
    c = Container(settings, v2_features=features)
    tool = c.graph_query_tool
    dev.check(tool is not None and c.graph_reader is not None, "Neo4j unavailable")
    files = [
        source,
        Path(__file__).resolve(),
        dev.PROFILE,
        dev.P0 / "pools.csv",
        *[
            dev.ROOT / ("backend/infrastructure/" + s + ".py")
            for s in (
                "eval/numeric_contract",
                "eval/v13_conditions",
                "research/planning",
                "tools/graph_tool",
                "tools/record_lookup",
            )
        ],
    ]
    save(
        out / "protocol.json",
        dict(
            scope="A only. exact path coverage, no retrieval or generation score",
            binding=c.release_binding,
            sha256={str(p.relative_to(dev.ROOT)): dev.sha(p) for p in files},
            cmd="python -B -m scripts.check_v13_record_coverage",
            fee_cny=0,
            questions=questions,
        ),
    )
    outputs = {}
    for key, q in questions.items():
        item = outputs[key] = {"task": c.planner_service.plan(query=q, messages=[]).task_type.value}
        try:
            parsed = parse_lookup(q)
        except UnsupportedTemplateQuery as e:
            item.update(status="unsupported", reason=str(e))
            continue
        if not parsed or parsed[0] != "source_record_lookup":
            item.update(status="outside")
            continue
        result = tool.query(q)
        docs = [row_to_document(row, i, result.method) for i, row in enumerate(result.rows)]
        dev.check(all(d.metadata.get("paper_id") in a for d in docs), key)
        projection = bind_conditions(q, docs)
        item.update(
            status=projection["status"],
            method=result.method,
            tool_status=result.status,
            rows=len(docs),
            projection=projection,
        )
    save(out / "predictions.json", outputs)
    scores = {}
    for key, x in outputs.items():
        if x["status"] != "bound":
            continue
        r = x["projection"]["records"][0]
        payload = {
            "record": {k: r[k] for k in ("material", "property", "value", "unit", "conditions")}
        }
        s = numeric_record_scores(references[key], json.dumps(payload))
        s["source_matches"] = r["paper"] in references[key].expected_papers
        scores[key] = s
    save(out / "scores.json", scores)
    summary = dict(
        count=len(outputs),
        states=Counter(x["status"] for x in outputs.values()),
        unsupported=Counter(x["reason"] for x in outputs.values() if "reason" in x),
        queried=sum("method" in x for x in outputs.values()),
        rows_returned=sum(bool(x.get("rows")) for x in outputs.values()),
        matching_target_and_paper=sum(
            s["correct"] and s["source_matches"] for s in scores.values()
        ),
        seconds=time.monotonic() - begin,
        fee_cny=0,
    )
    save(out / "report.json", summary)
    print(summary)


if __name__ == "__main__":
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING_V2="false",
        ANONYMIZED_TELEMETRY="False",
    )
    sys.addaudithook(_loopback_only)
    out = Path("outputs/eval/v1.3/record-coverage") / datetime.now().strftime(
        "dev-A-%Y%m%d-%H%M%S-%f"
    )
    out.mkdir(exist_ok=False, parents=True)
    print(out, flush=True)
    try:
        main(out)
    except Exception as e:
        save(out / "failed.json", dict(error=type(e).__name__))
        raise
