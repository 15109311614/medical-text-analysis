"""OpenAI-compatible API schemas (Pydantic models)."""

import time
import uuid
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="deepseek-r1-distill-qwen-1.5b")
    messages: List[Message]
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1, le=8192)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stream: bool = Field(default=False)


class Choice(BaseModel):
    index: int
    message: Optional[Message] = None
    delta: Optional[dict] = None
    finish_reason: Optional[str] = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Optional[Usage] = None


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "local"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: List[ModelInfo]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_info: dict


# ---- Helper functions ----

def create_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:12]}"


def create_timestamp() -> int:
    return int(time.time())


def make_completion_response(
    content: str, model: str, prompt_tokens: int = 0, completion_tokens: int = 0
) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id=create_completion_id(),
        created=create_timestamp(),
        model=model,
        choices=[
            Choice(
                index=0,
                message=Message(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def make_stream_chunk(
    content: str, model: str, index: int = 0, finish_reason: Optional[str] = None
) -> dict:
    chunk = {
        "id": create_completion_id(),
        "object": "chat.completion.chunk",
        "created": create_timestamp(),
        "model": model,
        "choices": [
            {
                "index": index,
                "delta": {"content": content} if finish_reason is None else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return chunk
