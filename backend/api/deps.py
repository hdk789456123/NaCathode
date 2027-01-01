from __future__ import annotations

from typing import cast

from fastapi import HTTPException, Request

from backend.application.eval.service import EvalService
from backend.application.export.service import ExportService
from backend.application.graph.service import GraphService
from backend.application.image_search.service import ImageSearchService
from backend.application.memory.service import MemoryService
from backend.application.research_chat.service import ResearchChatService
from backend.application.tasks.service import TasksService
from backend.config.containers import Container
from backend.config.settings import AppSettings
from backend.workflows.research.graph import ResearchWorkflow


def get_container(request: Request) -> Container:
    return cast(Container, request.app.state.container)


def get_settings(request: Request) -> AppSettings:
    return get_container(request).settings


def _current_system(request: Request) -> Container:
    container = get_container(request)
    try:
        _ = container.release_binding
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=503,
            detail="正式结构化索引或配套图谱尚未就绪，已停止请求，未使用历史数据。",
        ) from exc
    return container


def get_research_workflow(request: Request) -> ResearchWorkflow:
    """Return the primary phase-2 research workflow used by /chat and /chat/stream."""

    return _current_system(request).research_workflow


def get_research_chat_service(request: Request) -> ResearchChatService:
    """Build the frontend-facing chat service from the phase-2 workflow."""

    return _current_system(request).build_research_chat_service()


def get_memory_service(request: Request) -> MemoryService:
    """Return the frontend-facing memory service used by /memory routes."""

    return get_container(request).memory_service


def _require_catalog(container: Container) -> None:
    catalog = container.catalog
    if catalog is None or not all(
        (catalog.directory / name).is_file() for name in ("nodes.jsonl", "edges.jsonl")
    ):
        raise HTTPException(status_code=503, detail="当前检索版本暂未提供可用的 Measurement 图谱。")


def get_graph_service(request: Request) -> GraphService:
    """Return the frontend-facing graph service used by /graph routes."""

    container = _current_system(request)
    _require_catalog(container)
    return container.graph_service


def get_image_search_service(request: Request) -> ImageSearchService:
    """Return the frontend-facing image search service used by /image/search."""

    return get_container(request).image_search_service


def get_eval_service(request: Request) -> EvalService:
    """Return the frontend-facing eval service used by /eval/ragas routes."""

    container = _current_system(request) if request.method == "POST" else get_container(request)
    return container.eval_service


def get_export_service(request: Request) -> ExportService:
    """Return the frontend-facing export service used by /export routes."""

    container = _current_system(request)
    _require_catalog(container)
    return container.export_service


def get_tasks_service(request: Request) -> TasksService:
    """Return the frontend-facing tasks compat service used by /tasks/run."""

    return _current_system(request).tasks_service
