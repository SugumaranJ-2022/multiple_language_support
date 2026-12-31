from __future__ import annotations

from fastapi import APIRouter, File, UploadFile

from app.api.v1.modules.common import run_dedicated_tier_upload

router = APIRouter(prefix="/modules/base", tags=["v1-module-base"])


@router.post("/process")
async def process_base_module(file: UploadFile = File(...)) -> dict:
    """Module 2: Whisper Base INT8 -> NLLB-200 Distilled (English-only output)."""
    return await run_dedicated_tier_upload("whisper_base_nllb", "base", file)
