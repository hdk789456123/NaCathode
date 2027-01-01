"""Start the built frontend and API on loopback with paid providers disabled."""

from __future__ import annotations

import argparse
import os
import sys
import time

from scripts.check_local_retrieval import _via_frontend


def _loopback_only(event, args):
    if event not in {"socket.connect", "socket.getaddrinfo"}:
        return
    address = args[1] if event == "socket.connect" else args[0]
    host = address[0] if isinstance(address, tuple) else address
    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise RuntimeError("本机演示已禁用外部网络连接")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check startup and exit")
    parser.add_argument("--local-rewrite", action="store_true", help="Enable up to two offline retrieval retries")
    args = parser.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        ANONYMIZED_TELEMETRY="False",
        LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING_V2="false",
        SHORT_TEXT_14B_MODEL="",
        CHAT_PRIMARY_PROVIDER="none",
        CHAT_FAST_PROVIDER="none",
        CHAT_JUDGE_PROVIDER="none",
        VISION_PRIMARY_PROVIDER="none",
        OPENAI_API_KEY="",
        CHAT_JUDGE_API_KEY="",
        MCP_ENABLED="false",
        HYDE_ENABLED="false",
        SELF_RAG_ENABLED="false",
        CRAG_ENABLED="false",
        LLM_JUDGE_ENABLED="false",
        GRAPH_QUERY_TEXT2CYPHER="false",
        CORRECTIVE_RETRIEVAL_ENABLED=str(args.local_rewrite).lower(),
        LOCAL_REWRITE_ONLY="true",
        ANSWER_RETRY_ENABLED="false",
    )
    sys.addaudithook(_loopback_only)
    from backend.api.app import app
    from backend.infrastructure.ai.chat_models import ChatRole

    container = app.state.container
    if any(container.chat_model_registry.is_configured(role) for role in ChatRole):
        raise RuntimeError("检测到在线模型，已停止离线演示")
    if container.settings.mcp_enabled or container.v2_features.graph_query_text2cypher:
        raise RuntimeError("外部工具仍启用，已停止离线演示")
    with _via_frontend(app) as client:
        url = str(client.base_url).removesuffix("api/")
        client.get(url).raise_for_status()
        print(f"本机离线演示 {url}  按 Ctrl+C 结束", flush=True)
        if args.check:
            _ = container.release_binding
            response = client.get("graph/data", params={"q": "P0101"})
            if not container.retrieval_runtime.graph_retrieval_enabled:
                if container.has_bound_graph or response.status_code != 503:
                    raise RuntimeError("未绑定的图谱仍可访问")
                print(container.retrieval_runtime.collection_name, "图谱暂未启用")
                return
            graph = response.raise_for_status().json()
            if not graph["nodes"]:
                raise RuntimeError("演示图谱为空")
            print(graph.get("origin"), len(graph["nodes"]), "nodes")
            return
        try:
            while True:
                time.sleep(60)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
