"""FastAPI routes: OpenAI-compatible endpoints."""

import time
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request

from src.api.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    HealthResponse,
    Message,
    ModelInfo,
    ModelListResponse,
    make_completion_response,
)
from src.api.streaming import build_sse_response
from src.model.loader import ModelManager
from src.utils.gpu_monitor import get_gpu_info
from src.utils.logger import setup_logger

logger = setup_logger("api.routes")
router = APIRouter()


def get_model_manager() -> Optional[ModelManager]:
    """Get ModelManager singleton if initialized."""
    if ModelManager._instance and ModelManager._instance._initialized:
        return ModelManager._instance
    return None


@router.post("/chat/completions", response_model=None)
async def chat_completions(request: ChatCompletionRequest, http_request: Request):
    """OpenAI-compatible chat completions endpoint."""
    model_manager = get_model_manager()
    if model_manager is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    messages = [msg.model_dump() for msg in request.messages]

    if request.stream:
        return build_sse_response(request, model_manager)

    try:
        response_text = model_manager.generate(
            messages=messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )

        return make_completion_response(
            content=response_text,
            model=request.model,
        )
    except Exception as e:
        logger.error(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models", response_model=ModelListResponse)
async def list_models():
    """List available models."""
    model_info = ModelInfo(
        id="deepseek-r1-distill-qwen-1.5b",
        created=int(time.time()),
    )
    return ModelListResponse(data=[model_info])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check with GPU info."""
    model_loaded = get_model_manager() is not None
    return HealthResponse(
        status="ok" if model_loaded else "model_not_loaded",
        model_loaded=model_loaded,
        gpu_info=get_gpu_info(),
    )
