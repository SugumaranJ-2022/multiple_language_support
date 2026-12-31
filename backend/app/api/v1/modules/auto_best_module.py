from __future__ import annotations

from fastapi import APIRouter, File, UploadFile

from app.api.v1.modules.common import format_english_only_module_response
from app.api.v1.routes import _decode_upload
from app.core.orchestrator import orchestrator

router = APIRouter(prefix="/modules/auto-best", tags=["v1-module-auto-best"])


@router.post("/process")
async def process_auto_best_module(file: UploadFile = File(...)) -> dict:
    """Module 4: Evaluate Whisper Tiny, Base, and Small INT8, pick best output -> NLLB-200 (English-only)."""
    processed = await _decode_upload(file)
    res, comparison = await orchestrator.process_audio_auto_best_three(
        samples=processed.samples,
        duration_seconds=processed.duration_seconds,
        rms_level=processed.rms_level,
        peak_level=processed.peak_level,
        is_silent=processed.is_silent,
        is_clipped=processed.is_clipped,
    )
    return format_english_only_module_response("auto_best_tiny_base_small_nllb", res, model_comparison=comparison)
