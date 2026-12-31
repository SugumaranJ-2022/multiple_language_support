from __future__ import annotations

from fastapi import APIRouter, File, UploadFile

from app.api.v1.modules.common import run_dedicated_tier_upload

router = APIRouter(prefix="/modules/tiny", tags=["v1-module-tiny"])


@router.post("/process")
async def process_tiny_module(file: UploadFile = File(...)) -> dict:
    """Module 1: Whisper Tiny INT8 -> NLLB-200 Distilled (English-only output)."""
    return await run_dedicated_tier_upload("whisper_tiny_nllb", "tiny", file)
