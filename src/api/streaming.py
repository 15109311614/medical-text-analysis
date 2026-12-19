"""SSE streaming response helpers."""

import json
from typing import AsyncGenerator, List

from fastapi.responses import StreamingResponse

from src.api.schemas import ChatCompletionRequest, make_stream_chunk
from src.model.loader import ModelManager


def build_sse_response(
    request: ChatCompletionRequest, model_manager: ModelManager
) -> StreamingResponse:
    """Build a Server-Sent Events streaming response."""

    async def event_generator() -> AsyncGenerator[str, None]:
        messages = [msg.model_dump() for msg in request.messages]

        for token_text in model_manager.generate_stream(
            messages=messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        ):
            chunk = make_stream_chunk(
                content=token_text,
                model=request.model,
            )
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        final_chunk = make_stream_chunk(
            content="",
            model=request.model,
            finish_reason="stop",
        )
        yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
