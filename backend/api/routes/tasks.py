from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from openai import OpenAIError

from backend.api.deps import _current_system, _require_catalog, get_settings, get_tasks_service
from backend.api.schemas.chat import ChatRequest, ChatResponse
from backend.application.tasks.materials import (
    ModelUnavailableError,
    PredictionRequest,
    ScreenRequest,
    predict,
    screen,
)
from backend.application.tasks.service import TasksService
from backend.application.tasks.short_text import ExcerptRequest, ExcerptResult, extract_excerpt
from backend.config.containers import Container
from backend.config.settings import AppSettings
from backend.infrastructure.ingestion.llm_extraction.client import OpenAICompatibleBackend
from backend.infrastructure.ingestion.llm_extraction.config import ExtractionSettings

router = APIRouter(prefix="/tasks", tags=["tasks"])


@router.post("/run", response_model=ChatResponse)
def run_task(
    request: ChatRequest,
    service: Annotated[TasksService, Depends(get_tasks_service)],
) -> ChatResponse:
    payload = service.run(
        query=request.query,
        mode=request.mode,
        history=[message.model_dump() for message in request.history],
        session_id=request.session_id,
        user_id=request.user_id,
    )
    return ChatResponse.model_validate(payload)


@router.post("/predict")
def predict_material(
    request: PredictionRequest, container: Annotated[Container, Depends(_current_system)]
):
    try:
        return predict(container.settings.project_root, request)
    except ModelUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    except (FileNotFoundError, ImportError) as exc:
        raise HTTPException(503, "本地预测模型或依赖未安装") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/materials")
def screen_materials(
    request: ScreenRequest, container: Annotated[Container, Depends(_current_system)]
):
    if container.catalog is None:
        raise HTTPException(503, "当前检索版本暂未提供可用的配套图谱，无法筛选材料。")
    _require_catalog(container)
    try:
        return screen(container.catalog, request)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/extract-text")
async def extract_text(
    request: ExcerptRequest, settings: Annotated[AppSettings, Depends(get_settings)]
) -> ExcerptResult:
    model = settings.short_text_14b_model.strip()
    if not model.startswith("qwen3-14b-") or "-ft-" in model or model.endswith("-"):
        raise HTTPException(503, "微调 14B 当前未部署。仍可使用文献筛选与对比。")
    config = ExtractionSettings()
    if not config.api_key or not config.base_url:
        raise HTTPException(503, "短文本抽取服务尚未配置。")
    # Use the exact generation settings evaluated on the held-out papers.
    config = config.model_copy(
        update=dict(
            model=model,
            temperature=0.0,
            max_output_tokens=768,
            disable_thinking=True,
            max_retries=0,
        )
    )
    try:
        backend = OpenAICompatibleBackend(
            config, usage_component="short_text_14b", request_scoped_client=True, json_mode=False
        )
        return await extract_excerpt(request, backend)
    except (OpenAIError, ValueError) as exc:
        raise HTTPException(502, "短文本抽取未完成或响应格式异常，未自动重试。") from exc
