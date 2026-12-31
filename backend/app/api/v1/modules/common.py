from __future__ import annotations

from dataclasses import asdict

from fastapi import UploadFile

from app.api.v1.routes import _decode_upload
from app.core.orchestrator import OrchestrationResult, orchestrator
from app.services.routing_policy import WhisperTier


def format_english_only_module_response(
    module_id: str,
    res: OrchestrationResult,
    model_comparison: list[dict] | None = None,
) -> dict:
    """Return strict English-only output payload for dedicated Whisper -> NLLB modules."""
    payload = {
        "module": module_id,
        "source_text": res.source_text,
        "english_text": res.english_text,
        "detected_language": res.detected_language,
        "language_probability": res.language_probability,
        "selected_model": res.selected_model,
        "translation_engine": "nllb-200-distilled-int8",
        "target_language": "eng_Latn",
        "output_language": "en",
        "bypassed_nllb": res.translation.bypassed_nllb if res.translation else False,
        "model_selection_reason": res.model_selection_reason,
        "quality_score": res.quality_assessment.quality_score,
        "quality_classification": res.quality_assessment.classification,
        "lifecycle_steps": res.lifecycle_steps,
        "processing_status": res.status,
        "transcription_ms": res.transcription_ms,
        "translation_ms": res.translation_ms,
        "total_duration_ms": res.total_duration_ms,
        "correlation_id": res.correlation_id,
    }
    if model_comparison is not None:
        payload["model_comparison"] = model_comparison
    return payload


async def run_dedicated_tier_upload(module_id: str, tier: WhisperTier, file: UploadFile) -> dict:
    processed = await _decode_upload(file)
    res = await orchestrator.process_audio_with_tier(
        tier=tier,
        samples=processed.samples,
        duration_seconds=processed.duration_seconds,
        rms_level=processed.rms_level,
        peak_level=processed.peak_level,
        is_silent=processed.is_silent,
        is_clipped=processed.is_clipped,
    )
    return format_english_only_module_response(module_id, res)
