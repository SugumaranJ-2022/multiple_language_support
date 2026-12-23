from __future__ import annotations

from fastapi import APIRouter

from app.core.config import settings
from app.schemas.api_schemas import HealthResponse
from app.services.fallback_translator import fallback_translator
from app.services.language_detector import SUPPORTED_LANGUAGES
from app.services.model_manager import model_manager

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        environment=settings.APP_ENV,
        output_language="en",
    )


@router.get("/ready")
async def readiness_check() -> dict:
    status = model_manager.get_status()
    return {
        "ready": status.state == "ready",
        "model_name": status.model_name,
        "state": status.state,
        "device": status.device,
        "translator_ready": fallback_translator.is_loaded(),
        "output_language": "en",
    }


@router.get("/languages")
async def get_supported_languages() -> dict:
    return {
        "auto_detect_enabled_by_default": True,
        "output_language": "en",
        "languages": SUPPORTED_LANGUAGES,
    }
