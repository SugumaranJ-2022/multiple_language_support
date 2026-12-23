from __future__ import annotations

import json
import re
import time
import unicodedata
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import settings
from app.services.audio_processor import decode_audio_file
from app.services.speech_engine import speech_engine

router = APIRouter(prefix="/api/dev/eval", tags=["dev-eval"])

DEV_EVAL_DIR = Path(__file__).resolve().parents[3] / "data" / "dev_eval"
PUNCT_RE = re.compile(r"[^\w\s\u0900-\u0D7F]+", re.UNICODE)
REC_ID_RE = re.compile(r"^[a-f0-9]{8}$")
ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".webm", ".m4a", ".ogg", ".flac"}


def _norm(text: str) -> str:
    return " ".join(PUNCT_RE.sub(" ", unicodedata.normalize("NFC", text or "").lower().strip()).split())


def _lev(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ta in enumerate(a, start=1):
        curr = [i]
        for j, tb in enumerate(b, start=1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ta == tb else 1)))
        prev = curr
    return prev[-1]


def _wer_cer(ref: str, hyp: str) -> tuple[float, float]:
    rn, hn = _norm(ref), _norm(hyp)
    rw, hw = rn.split(), hn.split()
    wer = (_lev(rw, hw) / max(1, len(rw))) * 100.0 if rw else 0.0
    rc, hc = list(rn.replace(" ", "")), list(hn.replace(" ", ""))
    cer = (_lev(rc, hc) / max(1, len(rc))) * 100.0 if rc else 0.0
    return round(wer, 2), round(cer, 2)


def _ensure_dev_mode() -> None:
    if settings.APP_ENV == "production":
        raise HTTPException(status_code=403, detail="Developer evaluation utility is disabled in production.")
    DEV_EVAL_DIR.mkdir(parents=True, exist_ok=True)


@router.get("/recordings")
async def list_dev_recordings() -> dict:
    _ensure_dev_mode()
    items = []
    for meta_file in sorted(DEV_EVAL_DIR.glob("*.json")):
        try:
            items.append(json.loads(meta_file.read_text(encoding="utf-8")))
        except Exception:
            continue
    return {"recordings": items}


@router.post("/recordings")
async def save_dev_recording(
    file: UploadFile = File(...),
    consent: bool = Form(...),
    expected_languages: str = Form("auto"),
    expected_native_text: str = Form(""),
    expected_english_text: str = Form(""),
) -> dict:
    _ensure_dev_mode()
    if not consent:
        raise HTTPException(status_code=400, detail="Explicit user consent is required to save local test audio.")

    rec_id = str(uuid.uuid4())[:8]
    ext = Path(file.filename or "audio.wav").suffix.lower() or ".wav"
    if ext not in ALLOWED_AUDIO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format '{ext}'.")
    payload = await file.read()
    if not payload or len(payload) > settings.max_upload_size_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty or exceeds size limit.")
    audio_path = DEV_EVAL_DIR / f"{rec_id}{ext}"
    audio_path.write_bytes(payload)

    meta = {
        "id": rec_id,
        "audio_file": audio_path.name,
        "expected_languages": [s.strip() for s in expected_languages.split(",") if s.strip()],
        "expected_native_text": expected_native_text,
        "expected_english_text": expected_english_text,
        "created_at": time.time(),
    }
    (DEV_EVAL_DIR / f"{rec_id}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


@router.post("/recordings/{rec_id}/run")
async def evaluate_dev_recording(rec_id: str) -> dict:
    _ensure_dev_mode()
    if not REC_ID_RE.match(rec_id):
        raise HTTPException(status_code=400, detail="Invalid recording ID.")
    meta_path = DEV_EVAL_DIR / f"{rec_id}.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Recording not found.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    audio_path = DEV_EVAL_DIR / meta["audio_file"]
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio file missing.")

    proc = decode_audio_file(audio_path, target_sample_rate=settings.SAMPLE_RATE)
    t0 = time.perf_counter()
    stt = await speech_engine.transcribe_source_audio(proc.samples, proc.duration_seconds)
    stt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    en_text, val_status = await speech_engine.translate_text_or_audio(
        stt.original_text,
        stt.language_metadata.primary_language,
        samples=proc.samples,
    )
    xlate_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    wer, cer = _wer_cer(meta.get("expected_native_text", ""), stt.original_text)
    return {
        "id": rec_id,
        "detected_languages": stt.language_metadata.detected_languages,
        "actual_native_text": stt.original_text,
        "actual_english_text": en_text,
        "validation_status": val_status,
        "wer_pct": wer,
        "cer_pct": cer,
        "stt_ms": stt_ms,
        "xlate_ms": xlate_ms,
    }


@router.delete("/recordings/{rec_id}")
async def delete_dev_recording(rec_id: str) -> dict:
    _ensure_dev_mode()
    if not REC_ID_RE.match(rec_id):
        raise HTTPException(status_code=400, detail="Invalid recording ID.")
    meta_path = DEV_EVAL_DIR / f"{rec_id}.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        audio_path = DEV_EVAL_DIR / meta.get("audio_file", "")
        if audio_path.exists():
            audio_path.unlink()
        meta_path.unlink()
    return {"deleted": rec_id}
