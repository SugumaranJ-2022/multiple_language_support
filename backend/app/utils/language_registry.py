from __future__ import annotations

import re
from dataclasses import dataclass

TARGET_NLLB_CODE = "eng_Latn"

# Centralized Whisper ISO-639-1 -> NLLB-200 Flores-200 mapping registry
WHISPER_TO_NLLB: dict[str, str] = {
    "en": "eng_Latn",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "ml": "mal_Mlym",
    "hi": "hin_Deva",
    "kn": "kan_Knda",
    "mr": "mar_Deva",
    "bn": "ben_Beng",
    "gu": "guj_Gujr",
    "pa": "pan_Guru",
    "ur": "urd_Arab",
    "ne": "npi_Deva",
    "si": "sin_Sinh",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "nl": "nld_Latn",
    "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl",
    "pl": "pol_Latn",
    "tr": "tur_Latn",
    "ar": "arb_Arab",
    "fa": "pes_Arab",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "zh": "zho_Hans",
    "vi": "vie_Latn",
    "th": "tha_Thai",
    "id": "ind_Latn",
    "ms": "zsm_Latn",
}

SCRIPT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ta", re.compile(r"[\u0B80-\u0BFF]")),
    ("te", re.compile(r"[\u0C00-\u0C7F]")),
    ("kn", re.compile(r"[\u0C80-\u0CFF]")),
    ("ml", re.compile(r"[\u0D00-\u0D7F]")),
    ("hi", re.compile(r"[\u0900-\u097F]")),
    ("bn", re.compile(r"[\u0980-\u09FF]")),
    ("gu", re.compile(r"[\u0A80-\u0AFF]")),
    ("pa", re.compile(r"[\u0A00-\u0A7F]")),
    ("ar", re.compile(r"[\u0600-\u06FF]")),
    ("ja", re.compile(r"[\u3040-\u30FF]")),
    ("ko", re.compile(r"[\uAC00-\uD7AF]")),
    ("zh", re.compile(r"[\u4E00-\u9FFF]")),
    ("ru", re.compile(r"[\u0400-\u04FF]")),
)


@dataclass(frozen=True)
class LanguageMappingResult:
    whisper_code: str
    nllb_code: str | None
    supported: bool
    inferred_from_script: bool = False
    reason: str = ""


def normalize_whisper_code(code: str | None) -> str:
    raw = (code or "unknown").strip().lower()
    if not raw or raw in ("auto", "unknown", "none"):
        return "unknown"
    return raw.split("-")[0].split("_")[0]


def detect_script_language(text: str) -> str | None:
    """Detect non-Latin script language directly from Unicode ranges."""
    for code, pattern in SCRIPT_PATTERNS:
        if pattern.search(text or ""):
            return code
    return None


def resolve_nllb_source_code(
    whisper_code: str | None,
    text: str | None = None,
) -> LanguageMappingResult:
    """Map a Whisper language code (and optional text script signal) to an NLLB-200 code."""
    norm = normalize_whisper_code(whisper_code)
    script_lang = detect_script_language(text or "")

    # Script overrides uncertain/English labels when non-Latin script is actually present
    if script_lang is not None and (norm in ("unknown", "en") or norm != script_lang):
        nllb = WHISPER_TO_NLLB.get(script_lang)
        if nllb:
            return LanguageMappingResult(
                whisper_code=script_lang,
                nllb_code=nllb,
                supported=True,
                inferred_from_script=True,
                reason=f"Resolved '{script_lang}' -> '{nllb}' from Unicode script.",
            )

    if norm in WHISPER_TO_NLLB:
        return LanguageMappingResult(
            whisper_code=norm,
            nllb_code=WHISPER_TO_NLLB[norm],
            supported=True,
            inferred_from_script=False,
            reason=f"Mapped '{norm}' -> '{WHISPER_TO_NLLB[norm]}'.",
        )

    return LanguageMappingResult(
        whisper_code=norm,
        nllb_code=None,
        supported=False,
        inferred_from_script=False,
        reason=f"Language '{norm}' has no configured NLLB-200 mapping.",
    )
