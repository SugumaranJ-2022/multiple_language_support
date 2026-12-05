from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_LANGUAGES = [
    {"code": "en", "name": "English", "native_name": "English", "input_supported": True, "output_supported": True},
    {"code": "ta", "name": "Tamil", "native_name": "தமிழ்", "input_supported": True, "output_supported": False},
    {"code": "te", "name": "Telugu", "native_name": "తెలుగు", "input_supported": True, "output_supported": False},
    {"code": "ml", "name": "Malayalam", "native_name": "മലയാളം", "input_supported": True, "output_supported": False},
    {"code": "hi", "name": "Hindi", "native_name": "हिन्दी", "input_supported": True, "output_supported": False},
    {"code": "auto", "name": "Mixed / Auto-Detect", "native_name": "Auto", "input_supported": True, "output_supported": False},
]

LANGUAGE_NAME_MAP = {item["code"]: item["name"] for item in SUPPORTED_LANGUAGES}


@dataclass
class LanguageMetadata:
    primary_language: str
    primary_language_name: str
    detected_languages: list[str]
    is_mixed_language: bool
    confidence: float | None
    low_confidence: bool


def build_language_metadata(
    detected_codes: list[str],
    primary_probability: float | None = None,
) -> LanguageMetadata:
    """Summarize detected languages without overclaiming word-level certainty."""
    unique_codes: list[str] = []
    for code in detected_codes:
        norm = (code or "unknown").lower()
        if norm not in unique_codes:
            unique_codes.append(norm)

    if not unique_codes:
        return LanguageMetadata(
            primary_language="unknown",
            primary_language_name="Unknown",
            detected_languages=[],
            is_mixed_language=False,
            confidence=primary_probability,
            low_confidence=True,
        )

    primary = unique_codes[0]
    low_confidence = primary_probability is not None and primary_probability < 0.45
    return LanguageMetadata(
        primary_language=primary,
        primary_language_name=LANGUAGE_NAME_MAP.get(primary, primary.upper()),
        detected_languages=unique_codes,
        is_mixed_language=len(unique_codes) > 1,
        confidence=round(primary_probability, 3) if primary_probability is not None else None,
        low_confidence=low_confidence,
    )
