"""Exercise the local full-corpus API without external network calls or paid inference."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def _via_frontend(app):
    """Serve only on loopback, using the built Next.js proxy and no external model."""
    import httpx
    import uvicorn

    frontend = Path(__file__).resolve().parents[1] / "frontend"
    if not (frontend / ".next/BUILD_ID").is_file():
        raise RuntimeError("Run npm --prefix frontend run build before --loopback")
    with socket.socket() as backend, socket.socket() as reservation:
        backend.bind(("127.0.0.1", 0))
        port = backend.getsockname()[1]
        reservation.bind(("127.0.0.1", 0))
        web_port = reservation.getsockname()[1]
        reservation.close()
        server = uvicorn.Server(uvicorn.Config(app, loop="asyncio", log_level="warning"))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [backend]}, daemon=True)
        env = dict(
            PATH=os.environ["PATH"],
            BACKEND_URL=f"http://127.0.0.1:{port}",
            NEXT_TELEMETRY_DISABLED="1",
            BACKEND_API_AUTH_TOKEN="",
            API_AUTH_TOKEN="",
        )
        with subprocess.Popen(
            [
                "node",
                "node_modules/next/dist/bin/next",
                "start",
                "--hostname",
                "127.0.0.1",
                "--port",
                str(web_port),
            ],
            cwd=frontend,
            env=env,
        ) as web:
            worker.start()
            try:
                with httpx.Client(
                    base_url=f"http://127.0.0.1:{web_port}/api/", timeout=180, trust_env=False
                ) as client:
                    for _ in range(100):
                        if web.poll() is not None or not worker.is_alive():
                            raise RuntimeError("Loopback server exited")
                        try:
                            if server.started and client.get("health").json().get("status") == "ok":
                                break
                        except httpx.ConnectError:
                            pass
                        time.sleep(0.1)
                    else:
                        raise RuntimeError("Local frontend proxy did not become ready")
                    yield client
            finally:
                web.terminate()
                server.should_exit = True
                worker.join(timeout=10)
                try:
                    web.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    web.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--profile", default="config/retrieval-full.json")
    parser.add_argument("--loopback", action="store_true", help="Include the local Next.js proxy")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING_V2="false",
        TOKENIZERS_PARALLELISM="false",
        ANONYMIZED_TELEMETRY="False",
    )
    attempts = []

    def guard(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            host = _args[0] if event == "socket.getaddrinfo" else _args[1][0]
            if args.loopback and host == "127.0.0.1":
                return
            attempts.append(event)
            raise RuntimeError("offline check blocked network access")

    sys.addaudithook(guard)
    from fastapi.testclient import TestClient

    from backend.api.app import create_app
    from backend.infrastructure.diagnostics import capture_degradations
    from backend.infrastructure.eval.workflow_protocol import (
        IsolatedAppSettings,
        IsolatedV2Features,
    )

    settings = IsolatedAppSettings(
        _env_file=None,
        api_retrieval_profile=args.profile,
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
    app = create_app(settings)
    container = app.state.container
    container._v2_features = IsolatedV2Features(_env_file=None)
    binding = container.release_binding
    runtime = container.retrieval_runtime
    start = time.monotonic()
    print("Validating full index", flush=True)
    graph_enabled = runtime.graph_retrieval_enabled
    if graph_enabled != container.has_bound_graph:
        raise RuntimeError("Graph binding differs from runtime settings")
    if not graph_enabled and any(x is not None for x in (
        container.catalog, container.graph_reader, container.graph_query_tool,
    )):
        raise RuntimeError("Unbound graph service is active")
    query = "Na3V2(PO4)3 rate capability"
    plan = container.planner_service.plan(query=query, messages=[])
    with capture_degradations() as events:
        context = container.retrieval_service.retrieve(query=query, plan=plan)
    index = container.retrieval_service.structured.index
    channels = {
        channel: len(context.retrieved_by_tool.get(channel, ()))
        for channel in ("dense", "sparse", "bm25", "rrf", "reranked")
    }
    if not all(channels.values()):
        raise RuntimeError(f"Empty search channel: {channels}")
    print("Channels", channels, flush=True)
    if not context.documents or not all(
        d.metadata.get("parent_id") and d.metadata.get("parent_pages")
        for d in context.documents
    ):
        raise RuntimeError("Missing parent evidence or pages")
    reranked = sum("reranker_score" in doc.metadata for doc in context.documents)
    graph_docs = len(context.graph_rag.evidence_documents) if context.graph_rag else 0
    print("Reranked, graph documents, diagnostics", reranked, graph_docs, events, flush=True)
    if (reranked != len(context.documents) or bool(graph_docs) != graph_enabled
            or (not graph_enabled and context.graph_rag is not None) or events):
        raise RuntimeError("Incomplete rerank or graph retrieval")
    results = {}
    disabled_routes = {}
    with _via_frontend(app) if args.loopback else TestClient(app) as client:
        if not graph_enabled:
            for route in ("graph/data", "graph/export", "export/csv", "export/jsonl", "tasks/materials"):
                response = (
                    client.post(route, json={"property": "specific_capacity"})
                    if route == "tasks/materials" else client.get(route)
                )
                disabled_routes[route] = response.status_code
                if response.status_code != 503 or "图谱" not in response.json().get("detail", ""):
                    raise RuntimeError(f"Expected unavailable graph at {route}: {response.status_code}")
        for route in ("chat", "chat/stream", "tasks/run"):
            response = client.post(route, json={"query": query})
            response.raise_for_status()
            if route != "chat/stream":
                payload = response.json()
            else:
                frames = response.text.replace("\r\n", "\n").strip().split("\n\n")
                if not frames[-1].startswith("event: done"):
                    raise RuntimeError("Missing stream completion")
                payload = json.loads(frames[-1].split("data:", 1)[1])
                (args.out / "stream.txt").write_text(response.text)
            if not (
                payload.get("citations")
                and payload.get("result", {}).get("answer")
                and bool((payload.get("graph_rag") or {}).get("graph_context")) == graph_enabled
            ):
                raise RuntimeError(f"Incomplete response from {route}: {list(payload)}")
            if not all(c.get("paper_id") and c.get("chunk_id") for c in payload["citations"]):
                raise RuntimeError(f"Missing source anchors in {route}")
            if not graph_enabled and not all(
                c["chunk_id"].startswith("structured:") and c.get("page") is not None
                and not c.get("graph_version") for c in payload["citations"]
            ):
                raise RuntimeError(f"Unexpected citation source in {route}")
            if not payload["traces"] or any(trace["status"] != "completed" for trace in payload["traces"]):
                raise RuntimeError(f"Incomplete workflow in {route}")
            results[route] = len(payload["citations"])
            if route == "chat":
                (args.out / "chat.json").write_text(json.dumps(payload, ensure_ascii=False))
            print(route, results[route], flush=True)
    if attempts:
        raise RuntimeError(f"Unexpected network attempts: {attempts}")
    summary = dict(
        binding=binding,
        collection=runtime.collection_name,
        graph_enabled=graph_enabled,
        disabled_routes=disabled_routes,
        expanded_documents=len(context.documents),
        rows=index.manifest["rows"],
        channels=channels,
        reranked=reranked,
        graph_documents=graph_docs,
        citations=results,
        external_network_attempts=attempts,
        via_frontend_proxy=args.loopback,
        paid_calls=0,
        qa_quality_evaluated=False,
        seconds=round(time.monotonic() - start, 2),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
