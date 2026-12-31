from __future__ import annotations

from fastapi import APIRouter, File, UploadFile

from app.api.v1.modules.common import run_dedicated_tier_upload

router = APIRouter(prefix="/modules/small", tags=["v1-module-small"])


@router.post("/process")
async def process_small_module(file: UploadFile = File(...)) -> dict:
    """Module 3: Whisper Small INT8 -> NLLB-200 Distilled (English-only output)."""
    return await run_dedicated_tier_upload("whisper_small_nllb", "small", file)
