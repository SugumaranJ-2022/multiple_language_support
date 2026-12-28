from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from app.core.config import settings
from app.services.fallback_translator import fallback_translator
from app.services.model_manager import model_manager
from app.services.output_validation_service import validate_final_english_output
from app.utils.language_registry import (
    TARGET_NLLB_CODE,
    detect_script_language,
    resolve_nllb_source_code,
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।\n])\s+")


@dataclass
class EnglishTranslationOutput:
    english_text: str
    source_language: str
    nllb_source_code: str | None
    target_language: str
    bypassed_nllb: bool
    chunk_count: int
    translation_ms: float
    validation_status: str
    is_valid_english: bool
    issues: list[str] = field(default_factory=list)


def chunk_text_sentence_aware(text: str, max_chars: int = 350) -> list[str]:
    """Split long transcripts at sentence boundaries while keeping chunks compact for NLLB."""
    stripped = (text or "").strip()
    if not stripped:
        return []
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
    if not sentences:
        return [stripped]

    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(sent) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Split oversized unpunctuated sentence on word boundaries
            words = sent.split()
            buf = ""
            for w in words:
                cand = f"{buf} {w}".strip() if buf else w
                if len(cand) > max_chars and buf:
                    chunks.append(buf)
                    buf = w
                else:
                    buf = cand
            if buf:
                chunks.append(buf)
            continue

        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


class NLLBTranslationService:
    """Dedicated local CTranslate2 NLLB-200 Distilled INT8 English translation service."""

    def translate_to_english(
        self,
        text: str,
        source_language: str | None = "auto",
    ) -> EnglishTranslationOutput:
        t0 = time.perf_counter()
        stripped = (text or "").strip()
        if not stripped:
            return EnglishTranslationOutput(
                english_text="",
                source_language="unknown",
                nllb_source_code=None,
                target_language=TARGET_NLLB_CODE,
                bypassed_nllb=False,
                chunk_count=0,
                translation_ms=0.0,
                validation_status="empty",
                is_valid_english=False,
                issues=["Empty transcription input."],
            )

        mapping = resolve_nllb_source_code(source_language, text=stripped)

        # English bypass: skip NLLB when source is confirmed English and contains no non-Latin script
        if mapping.whisper_code == "en" and detect_script_language(stripped) is None:
            val = validate_final_english_output(stripped, source_text=stripped, source_lang="en")
            return EnglishTranslationOutput(
                english_text=val.cleaned_text if val.is_valid_english else "",
                source_language="en",
                nllb_source_code=TARGET_NLLB_CODE,
                target_language=TARGET_NLLB_CODE,
                bypassed_nllb=True,
                chunk_count=1,
                translation_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                validation_status=val.status,
                is_valid_english=val.is_valid_english,
                issues=val.issues,
            )

        if not mapping.supported or mapping.nllb_code is None:
            return EnglishTranslationOutput(
                english_text="",
                source_language=mapping.whisper_code,
                nllb_source_code=None,
                target_language=TARGET_NLLB_CODE,
                bypassed_nllb=False,
                chunk_count=0,
                translation_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                validation_status="unsupported_language",
                is_valid_english=False,
                issues=[mapping.reason],
            )

        if not fallback_translator.is_available():
            return EnglishTranslationOutput(
                english_text="",
                source_language=mapping.whisper_code,
                nllb_source_code=mapping.nllb_code,
                target_language=TARGET_NLLB_CODE,
                bypassed_nllb=False,
                chunk_count=0,
                translation_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                validation_status="engine_unavailable",
                is_valid_english=False,
                issues=["Local NLLB-200 INT8 engine is unavailable."],
            )

        chunks = chunk_text_sentence_aware(stripped, max_chars=350)
        translated_parts: list[str] = []
        with model_manager.use_model("nllb-200-int8"):
            for chunk in chunks:
                # Preserve pure-English chunks in mixed-language documents without calling NLLB
                if detect_script_language(chunk) is None and mapping.whisper_code == "en":
                    translated_parts.append(chunk)
                    continue
                res = fallback_translator.translate_text(
                    chunk,
                    source_lang_code=mapping.whisper_code,
                    target_lang_code="en",
                )
                if not res.available or not res.translated_text:
                    return EnglishTranslationOutput(
                        english_text="",
                        source_language=mapping.whisper_code,
                        nllb_source_code=mapping.nllb_code,
                        target_language=TARGET_NLLB_CODE,
                        bypassed_nllb=False,
                        chunk_count=len(chunks),
                        translation_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        validation_status="translation_failed",
                        is_valid_english=False,
                        issues=[res.reason or "NLLB translation failed for chunk."],
                    )
                translated_parts.append(res.translated_text.strip())

        combined = " ".join(p for p in translated_parts if p).strip()
        val = validate_final_english_output(combined, source_text=stripped, source_lang=mapping.whisper_code)
        return EnglishTranslationOutput(
            english_text=val.cleaned_text if val.is_valid_english else "",
            source_language=mapping.whisper_code,
            nllb_source_code=mapping.nllb_code,
            target_language=TARGET_NLLB_CODE,
            bypassed_nllb=False,
            chunk_count=len(chunks),
            translation_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            validation_status=val.status,
            is_valid_english=val.is_valid_english,
            issues=val.issues,
        )


nllb_translation_service = NLLBTranslationService()
