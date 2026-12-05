from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import health, history, models, settings as settings_api, translation, websocket
from app.core.config import settings
from app.core.logging import logger, request_id_ctx
from app.database.session import init_db
from app.services.model_manager import model_manager


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    logger.info(f"{settings.APP_NAME} backend starting (env={settings.APP_ENV}, model={settings.WHISPER_MODEL}).")
    yield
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
