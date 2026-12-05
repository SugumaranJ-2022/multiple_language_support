from __future__ import annotations

import re
import threading
from dataclasses import dataclass

from app.core.config import settings
from app.core.logging import logger

INDICTRANS2_LANG_CODES = {
    "en": "eng_Latn",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "ml": "mal_Mlym",
    "hi": "hin_Deva",
}

TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
MALAYALAM_RE = re.compile(r"[\u0D00-\u0D7F]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


@dataclass
class FallbackTranslationResult:
    available: bool
    translated_text: str | None
    source_language_id: str | None
    reason: str | None = None


def infer_lang_code_from_script(text: str, hint: str | None = None) -> str:
    if TAMIL_RE.search(text):
        return "ta"
    if TELUGU_RE.search(text):
        return "te"
    if MALAYALAM_RE.search(text):
        return "ml"
    if DEVANAGARI_RE.search(text):
        return "hi"
    if hint and hint in INDICTRANS2_LANG_CODES:
        return hint
    return "ta"


class FallbackTranslator:
    """Lazy-loaded local NLLB-200 secondary translation engine for Indic-to-English fallback."""

    MODEL_ID = "facebook/nllb-200-distilled-600M"

    def __init__(self) -> None:
        self._available: bool | None = None
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()

    def is_available(self) -> bool:
        if self._available is None:
            try:
                import sentencepiece  # noqa: F401
                import torch  # noqa: F401
                import transformers  # noqa: F401
                self._available = True
            except ImportError:
                self._available = False
        return self._available

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            cache_dir = str(settings.model_cache_path / "nllb")
            logger.info(f"Loading local NLLB-200 fallback model ({self.MODEL_ID})...")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.MODEL_ID,
                cache_dir=cache_dir,
                local_files_only=settings.MODEL_OFFLINE_MODE,
            )
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                self.MODEL_ID,
                cache_dir=cache_dir,
                local_files_only=settings.MODEL_OFFLINE_MODE,
            )
            self._model.eval()
            logger.info("Local NLLB-200 fallback model ready.")

    def translate_to_english(self, text: str, source_lang_code: str = "auto") -> FallbackTranslationResult:
        """Translate Indic source-script text to English locally using NLLB-200."""
        stripped = (text or "").strip()
        if not stripped:
            return FallbackTranslationResult(False, None, None, "Empty source text.")

        resolved_code = infer_lang_code_from_script(stripped, hint=source_lang_code)
        if resolved_code == "en":
            return FallbackTranslationResult(True, stripped, INDICTRANS2_LANG_CODES["en"], None)

        nllb_src = INDICTRANS2_LANG_CODES.get(resolved_code)
        if not nllb_src:
            return FallbackTranslationResult(False, None, None, f"Unsupported source language: {resolved_code}")

        if not self.is_available():
            return FallbackTranslationResult(
                available=False,
                translated_text=None,
                source_language_id=nllb_src,
                reason="Optional fallback dependencies (torch/transformers/sentencepiece) are not installed.",
            )

        try:
            import torch

            self._ensure_loaded()
            assert self._tokenizer is not None and self._model is not None

            self._tokenizer.src_lang = nllb_src
            inputs = self._tokenizer(stripped, return_tensors="pt", truncation=True, max_length=512)
            eng_token_id = self._tokenizer.convert_tokens_to_ids("eng_Latn")
            with torch.no_grad():
                generated_tokens = self._model.generate(
                    **inputs,
                    forced_bos_token_id=eng_token_id,
                    max_new_tokens=256,
                    num_beams=4,
                )
            translated = self._tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()
            return FallbackTranslationResult(
                available=True,
                translated_text=translated,
                source_language_id=nllb_src,
            )
        except Exception as exc:
            logger.warning(f"Fallback translation failed: {exc}")
            return FallbackTranslationResult(
                available=False,
                translated_text=None,
                source_language_id=nllb_src,
                reason=str(exc),
            )


fallback_translator = FallbackTranslator()
