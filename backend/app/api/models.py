from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.optimization.model_inspector import verify_model_integrity
from app.schemas.api_schemas import ModelLoadRequest, ModelStatusResponse, ProfileLoadRequest
from app.services.model_manager import MODEL_CATALOG, PERFORMANCE_PROFILES, model_manager

router = APIRouter(prefix="/api", tags=["models"])


def _to_status_response(s) -> ModelStatusResponse:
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
        engine=s.engine,
        profile=s.profile,
        active_model_size_mb=s.active_model_size_mb,
    )


@router.get("/models")
async def list_models() -> dict:
    status = model_manager.get_status()
    return {
        "models": MODEL_CATALOG,
        "profiles": list(PERFORMANCE_PROFILES.values()),
        "current_model": status.model_name,
        "current_engine": status.engine,
        "current_profile": status.profile,
        "active_model_size_mb": status.active_model_size_mb,
        "cuda_available": status.cuda_available,
        "cached_models": status.cached_models,
        "storage": model_manager.get_storage_summary(),
    }


@router.get("/model/status", response_model=ModelStatusResponse)
async def get_model_status() -> ModelStatusResponse:
    return _to_status_response(model_manager.get_status())


@router.get("/model/hardware")
async def get_model_hardware() -> dict:
    return model_manager.get_hardware_summary()


@router.get("/model/integrity")
async def get_model_integrity() -> dict:
    return verify_model_integrity()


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

    return _to_status_response(s)


@router.post("/model/profile", response_model=ModelStatusResponse)
async def load_profile(payload: ProfileLoadRequest) -> ModelStatusResponse:
    try:
        s = await model_manager.switch_profile(
            profile=payload.profile,
            preferred_device=payload.preferred_device,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to switch to profile '{payload.profile}'. {exc}",
        ) from exc

    return _to_status_response(s)
