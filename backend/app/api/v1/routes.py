from __future__ import annotations

import asyncio
from dataclasses import asdict

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.orchestrator import orchestrator
from app.core.security import (
    cleanup_temp_files,
    create_safe_temp_file,
    sanitize_filename,
    validate_audio_extension,
    validate_content_type,
)
from app.services.audio_processor import AudioProcessingError, decode_audio_file
from app.services.metrics import orchestrator_metrics
from app.services.model_manager import model_manager
from app.services.nllb_translation_service import nllb_translation_service

router = APIRouter(prefix="/api/v1", tags=["v1"])


class EnglishTranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    source_language: str = Field(default="auto", max_length=16)


async def _decode_upload(file: UploadFile):
    safe_name = sanitize_filename(file.filename)
    try:
        ext = validate_audio_extension(safe_name)
        validate_content_type(file.content_type)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    temp_path = create_safe_temp_file(suffix=ext)
    try:
        total_bytes = 0
        max_bytes = settings.max_upload_size_bytes
        with temp_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(status_code=413, detail="Uploaded audio exceeds maximum size limit.")
                out.write(chunk)
        return await asyncio.to_thread(decode_audio_file, temp_path)
    except AudioProcessingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        cleanup_temp_files([temp_path])


@router.post("/audio/process")
async def process_audio_v1(
    file: UploadFile = File(...),
    prefer_low_latency: bool = Form(False),
) -> dict:
    """Complete speech-to-English translation orchestrated across Whisper Base/Small + NLLB-200."""
    processed = await _decode_upload(file)
    res = await orchestrator.process_audio(
        samples=processed.samples,
        duration_seconds=processed.duration_seconds,
        rms_level=processed.rms_level,
        peak_level=processed.peak_level,
        is_silent=processed.is_silent,
        is_clipped=processed.is_clipped,
        prefer_low_latency=prefer_low_latency,
        translate_to_english=True,
    )
    return {
        "correlation_id": res.correlation_id,
        "english_text": res.english_text,
        "detected_language": res.detected_language,
        "language_probability": res.language_probability,
        "selected_model": res.selected_model,
        "initial_model": res.initial_model,
        "model_selection_reason": res.model_selection_reason,
        "retry_triggered": res.retry_triggered,
        "retry_reason": res.retry_reason,
        "quality_assessment": asdict(res.quality_assessment),
        "translation_status": res.translation.validation_status if res.translation else res.status,
        "bypassed_nllb": res.translation.bypassed_nllb if res.translation else False,
        "lifecycle_steps": res.lifecycle_steps,
        "processing_status": res.status,
        "transcription_ms": res.transcription_ms,
        "translation_ms": res.translation_ms,
        "total_duration_ms": res.total_duration_ms,
        "output_language": "en",
    }


@router.post("/audio/transcribe")
async def transcribe_audio_v1(
    file: UploadFile = File(...),
    prefer_low_latency: bool = Form(False),
) -> dict:
    """Internal transcription and model-routing diagnostics without NLLB translation."""
    processed = await _decode_upload(file)
    res = await orchestrator.process_audio(
        samples=processed.samples,
        duration_seconds=processed.duration_seconds,
        rms_level=processed.rms_level,
        peak_level=processed.peak_level,
        is_silent=processed.is_silent,
        is_clipped=processed.is_clipped,
        prefer_low_latency=prefer_low_latency,
        translate_to_english=False,
    )
    return {
        "correlation_id": res.correlation_id,
        "source_text": res.source_text,
        "detected_language": res.detected_language,
        "language_probability": res.language_probability,
        "selected_model": res.selected_model,
        "initial_model": res.initial_model,
        "model_selection_reason": res.model_selection_reason,
        "retry_triggered": res.retry_triggered,
        "quality_assessment": asdict(res.quality_assessment),
        "audio_signals": asdict(res.audio_signals),
        "lifecycle_steps": res.lifecycle_steps,
        "transcription_ms": res.transcription_ms,
        "total_duration_ms": res.total_duration_ms,
        "status": res.status,
    }


@router.post("/translation/english")
async def translate_to_english_v1(payload: EnglishTranslationRequest) -> dict:
    """Translate text into validated English using local NLLB-200 Distilled INT8."""
    out = await asyncio.to_thread(
        nllb_translation_service.translate_to_english,
        payload.text,
        payload.source_language,
    )
    if not out.is_valid_english:
        raise HTTPException(
            status_code=422,
            detail={
                "status": out.validation_status,
                "issues": out.issues,
            },
        )
    return asdict(out)


@router.get("/models/status")
async def get_models_status_v1() -> dict:
    """Return Base, Small, and NLLB-200 model status, active refs, and memory state."""
    return model_manager.get_all_model_statuses()


@router.get("/metrics")
async def get_metrics_v1() -> dict:
    """Return runtime latency, model usage, switching frequency, and resource utilization."""
    return orchestrator_metrics.snapshot()


from app.api.v1.modules import auto_best_router, base_router, small_router, tiny_router  # noqa: E402

router.include_router(tiny_router)
router.include_router(base_router)
router.include_router(small_router)
router.include_router(auto_best_router)
