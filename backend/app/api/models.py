from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas.api_schemas import ModelLoadRequest, ModelStatusResponse
from app.services.model_manager import MODEL_CATALOG, model_manager

router = APIRouter(prefix="/api", tags=["models"])


@router.get("/models")
async def list_models() -> dict:
    status = model_manager.get_status()
    return {
        "models": MODEL_CATALOG,
        "current_model": status.model_name,
        "cuda_available": status.cuda_available,
        "cached_models": status.cached_models,
    }


@router.get("/model/status", response_model=ModelStatusResponse)
async def get_model_status() -> ModelStatusResponse:
    s = model_manager.get_status()
    return ModelStatusResponse(
        model_name=s.model_name,
        state=s.state,
        device=s.device,
        compute_type=s.compute_type,
        cuda_available=s.cuda_available,
        cpu_threads=s.cpu_threads,
        offline_mode=s.offline_mode,
        load_time_ms=s.load_time_ms,
        error_message=s.error_message,
        cached_models=s.cached_models,
    )


@router.get("/model/recommend")
async def recommend_model(
    language: str | None = None,
    profile: str = "auto",
    duration_seconds: float | None = None,
) -> dict:
    return model_manager.recommend_model(
        language=language,
        duration_seconds=duration_seconds,
        profile=profile,
    )


@router.post("/model/load", response_model=ModelStatusResponse)
async def load_model(payload: ModelLoadRequest) -> ModelStatusResponse:
    try:
        s = await model_manager.switch_model(
            model_name=payload.model_name,
            preferred_device=payload.preferred_device,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to load model '{payload.model_name}'. {exc}",
        ) from exc

    return ModelStatusResponse(
        model_name=s.model_name,
        state=s.state,
        device=s.device,
        compute_type=s.compute_type,
        cuda_available=s.cuda_available,
        cpu_threads=s.cpu_threads,
        offline_mode=s.offline_mode,
        load_time_ms=s.load_time_ms,
        error_message=s.error_message,
        cached_models=s.cached_models,
    )
