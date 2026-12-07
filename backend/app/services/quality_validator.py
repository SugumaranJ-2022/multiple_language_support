from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.english_validator import validate_english_output
from app.services.fallback_translator import (
    DEVANAGARI_RE,
    KANNADA_RE,
    MALAYALAM_RE,
    TAMIL_RE,
    TELUGU_RE,
)

DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)?")

SOURCE_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|don't|doesn't|didn't|won't|can't|cannot|isn't|aren't|"
    r"இல்லை|வேண்டாம்|மாட்டேன்|क्यों नहीं|नहीं|मत|కాదు|లేదు|വയ്യ|ഇല്ല|ಅಲ್ಲ|ಇಲ್ಲ)\b",
    re.IGNORECASE,
)


@dataclass
class QualityReport:
    is_acceptable: bool
    status: str  # valid | uncertain | untranslated | script_mismatch | repetition | number_mismatch
    confidence_label: str  # high | medium | low
    issues: list[str]


def _has_target_script(text: str, target_lang: str) -> bool:
    if target_lang == "ta":
        return bool(TAMIL_RE.search(text))
    if target_lang == "te":
        return bool(TELUGU_RE.search(text))
    if target_lang == "kn":
        return bool(KANNADA_RE.search(text))
    if target_lang == "ml":
        return bool(MALAYALAM_RE.search(text))
    if target_lang == "hi":
        return bool(DEVANAGARI_RE.search(text))
    return True


def validate_translation_quality(
    source_text: str,
    translated_text: str,
    source_lang: str,
    target_lang: str,
) -> QualityReport:
    """Lightweight multilingual translation quality check without fabricating numeric scores."""
    src = (source_text or "").strip()
    tgt = (translated_text or "").strip()
    issues: list[str] = []

    if not tgt:
        return QualityReport(False, "uncertain", "low", ["Empty translation output."])

    if source_lang != target_lang and src.lower() == tgt.lower() and len(src) > 12:
        issues.append("Output appears identical to source text.")
        return QualityReport(False, "untranslated", "low", issues)

    if target_lang == "en":
        ev = validate_english_output(tgt)
        if not ev.is_valid_english:
            issues.append(f"English validation flagged: {ev.status}")
            return QualityReport(False, "uncertain", "low", issues)
    else:
        if not _has_target_script(tgt, target_lang):
            issues.append(f"Expected {target_lang} script not detected in output.")
            return QualityReport(False, "script_mismatch", "low", issues)

    # Check numeric preservation
    src_nums = DIGIT_RE.findall(src)
    if src_nums:
        tgt_nums = set(DIGIT_RE.findall(tgt))
        missing = [n for n in src_nums if n not in tgt_nums]
        if missing:
            issues.append(f"Numbers may have changed: {', '.join(missing)}")

    # Check abnormal word repetition
    words = tgt.lower().split()
    if len(words) >= 8:
        for i in range(4, len(words)):
            if words[i] == words[i - 1] == words[i - 2] == words[i - 3]:
                issues.append("Repeated token loop detected.")
                return QualityReport(False, "repetition", "low", issues)

    confidence = "medium" if issues else "high"
    return QualityReport(True, "valid", confidence, issues)
