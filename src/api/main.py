"""FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import config
from src.api.routes import router as api_router
from src.model.loader import ModelManager
from src.utils.logger import setup_logger

logger = setup_logger("api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load model; Shutdown: unload model."""
    logger.info("Starting API server, loading model...")
    try:
        ModelManager.get_instance(quantization=config.QUANTIZATION)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Model loading failed: {e}")
        raise
    yield
    logger.info("Shutting down, unloading model...")
    mgr = ModelManager._instance
    if mgr:
        mgr.unload()


app = FastAPI(
    title="Medical Text Analysis API",
    description="OpenAI-compatible API for DeepSeek-R1-Distill-Qwen-1.5B medical text analysis",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/v1")


@app.get("/")
async def root():
    return {"message": "Medical Text Analysis API", "docs": "/docs"}
