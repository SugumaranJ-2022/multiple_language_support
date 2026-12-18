from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import health, history, models, settings as settings_api, translation, websocket
from app.core.config import settings
from app.core.logging import logger, request_id_ctx
from app.database.session import init_db
from app.services.fallback_translator import fallback_translator
from app.services.model_manager import model_manager


async def _warmup_models() -> None:
    """Preload Whisper and IndicTrans2 in the background so the first utterance has zero cold-start delay."""
    try:
        await model_manager.ensure_loaded()
    except Exception as exc:
        logger.warning(f"Background Whisper warmup skipped: {exc}")
    try:
        if fallback_translator.is_available():
            await asyncio.to_thread(fallback_translator._ensure_loaded)
    except Exception as exc:
        logger.warning(f"Background NLLB-200 warmup skipped: {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    logger.info(f"{settings.APP_NAME} backend starting (env={settings.APP_ENV}, model={settings.WHISPER_MODEL}).")
    warmup_task: asyncio.Task | None = None
    if settings.APP_ENV != "test":
        warmup_task = asyncio.create_task(_warmup_models())
    yield
    if warmup_task is not None and not warmup_task.done():
        warmup_task.cancel()
    await model_manager.unload()
    logger.info(f"{settings.APP_NAME} backend shut down cleanly.")


app = FastAPI(
    title=settings.APP_NAME,
    description="Real-Time Multilingual Speech Recognition and English Translation System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    req_id = str(uuid.uuid4())[:8]
    token = request_id_ctx.set(req_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response
    finally:
        request_id_ctx.reset(token)


@app.exception_handler(Exception)
async def safe_global_exception_handler(_request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal error occurred. Please try again."},
    )


app.include_router(health.router)
app.include_router(models.router)
app.include_router(translation.router)
app.include_router(history.router)
app.include_router(settings_api.router)
app.include_router(websocket.router)
