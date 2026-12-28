from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.english_validator import validate_english_output
from app.utils.language_registry import detect_script_language

DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass
class OutputValidationResult:
    is_valid_english: bool
    status: str  # valid | empty | untranslated | non_english_script | uncertain
    cleaned_text: str
    issues: list[str]


def validate_final_english_output(
    translated_text: str,
    source_text: str = "",
    source_lang: str = "unknown",
) -> OutputValidationResult:
    """Strictly validate that final output is meaningful English and not raw source text."""
    tgt = (translated_text or "").strip()
    src = (source_text or "").strip()
    issues: list[str] = []

    if not tgt:
        return OutputValidationResult(False, "empty", "", ["Translation output is empty."])

    # Reject any remaining non-Latin script (Indic, Arabic, CJK, Cyrillic)
    remaining_script = detect_script_language(tgt)
    if remaining_script is not None:
        return OutputValidationResult(
            False,
            "non_english_script",
            "",
            [f"Non-English script ('{remaining_script}') remained in translated output."],
        )

    # Reject silently echoed non-English source text
    if source_lang not in ("en", "unknown") and src and tgt.lower() == src.lower() and len(src) > 6:
        return OutputValidationResult(
            False,
            "untranslated",
            "",
            ["Translated output is identical to non-English source text."],
        )

    ev = validate_english_output(tgt)
    if not ev.is_valid_english:
        return OutputValidationResult(
            False,
            ev.status,
            "",
            [f"English validation rejected output ({ev.status})."],
        )

    # Advisory check on numeric preservation
    src_nums = DIGIT_RE.findall(src)
    if src_nums:
        tgt_nums = set(DIGIT_RE.findall(ev.cleaned_text))
        missing = [n for n in src_nums if n not in tgt_nums]
        if missing:
            issues.append(f"Numeric mismatch: {', '.join(missing)}")

    return OutputValidationResult(True, "valid", ev.cleaned_text, issues)
