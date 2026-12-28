from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import dev_eval, health, history, models, settings as settings_api, translation, websocket
from app.api.v1 import router as v1_router
from app.core.config import settings
from app.core.logging import logger, request_id_ctx
from app.database.session import init_db
from app.services.fallback_translator import fallback_translator
from app.services.model_manager import model_manager


async def _warmup_models() -> None:
    """Preload models according to MODEL_LOADING_STRATEGY and available RAM."""
    if settings.MODEL_LOADING_STRATEGY in ("lazy", "on_demand") or not settings.ENABLE_MODEL_WARMUP:
        logger.info(f"Skipping eager warmup (strategy={settings.MODEL_LOADING_STRATEGY}).")
        return
    try:
        await model_manager.ensure_loaded()
        if settings.MODEL_LOADING_STRATEGY == "warm_cache":
            await asyncio.to_thread(model_manager.get_preview_model_sync)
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
app.include_router(v1_router)
if settings.APP_ENV != "production":
    app.include_router(dev_eval.router)


def _resolve_frontend_dist() -> Path | None:
    candidates: list[Path] = []
    if env_dist := os.environ.get("FRONTEND_DIST_DIR"):
        candidates.append(Path(env_dist))
    if base_dir := os.environ.get("LINGUAVOICE_BASE_DIR"):
        candidates.append(Path(base_dir) / "frontend" / "dist")
    candidates.append(Path(__file__).resolve().parents[2] / "frontend" / "dist")
    for cand in candidates:
        if (cand / "index.html").is_file():
            return cand
    return None


_FRONTEND_DIST = _resolve_frontend_dist()
if _FRONTEND_DIST is not None:
    _assets_dir = _FRONTEND_DIST / "assets"
    if _assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    async def serve_spa_root():
        return FileResponse(_FRONTEND_DIST / "index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa_fallback(full_path: str):
        if full_path in ("api", "ws") or full_path.startswith(("api/", "ws/")):
            raise HTTPException(status_code=404, detail="Not found")
        target = (_FRONTEND_DIST / full_path).resolve()
        try:
            target.relative_to(_FRONTEND_DIST.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Not found") from exc
        if target.is_file():
            return FileResponse(target)
        return FileResponse(_FRONTEND_DIST / "index.html")
