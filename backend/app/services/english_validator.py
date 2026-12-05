from __future__ import annotations

import re
from dataclasses import dataclass

TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
MALAYALAM_RE = re.compile(r"[\u0D00-\u0D7F]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
NON_LATIN_LETTER_RE = re.compile(
    r"[^\u0000-\u024F\u1E00-\u1EFF\s\d.,!?;:'\"()\[\]{}/\\@#$%^&*+=_~`<>|-₹€£¥]"
)

# Common Romanized non-English function words / verbs that indicate untranslated transliteration
ROMANIZED_NON_ENGLISH_TOKENS = {
    "irukku", "irukken", "irukke", "pannanum", "pannen", "pannunga", "enakku", "unnaku",
    "nalaikku", "naalaikku", "inniku", "innaikku", "epdi", "eppadi", "romba", "konjam",
    "cheyali", "chestanu", "velthanu", "velthunnanu", "nenu", "meeru", "manam", "ikkada",
    "undhi", "undi", "chala", "manchidi", "repu", "ninna",
    "und", "undu", "aanu", "alla", "cheyyam", "njan", "enikku", "ningal", "naale", "innu",
    "hai", "hain", "nahi", "nahin", "kya", "mein", "mujhe", "hum", "aap", "lekin", "kyunki",
    "hogaya", "hogi", "karna", "karo", "bahut", "accha", "acha", "kal", "aaj",
}

# Morphological suffixes/clusters typical of Romanized Indic transliterations (secondary signal)
ROMANIZED_INDIC_SUFFIX_RE = re.compile(
    r"\b[a-z]{3,}(?:kunar|kuner|purul|porul|nanum|kiren|poren|thaan|thanu|stanu|yali|kkum|gal)\b",
    re.IGNORECASE,
)

KNOWN_HALLUCINATIONS = {
    "thank you for watching",
    "thanks for watching",
    "subscribe to my channel",
    "please subscribe",
    "you",
    "...",
}


@dataclass
class ValidationResult:
    is_valid_english: bool
    status: str  # valid | non_english_script | romanized_non_english | empty | hallucination_filtered | abnormal_repetition
    detected_scripts: list[str]
    romanized_hits: list[str]
    cleaned_text: str
    is_sentence_complete: bool = True
    user_notice: str | None = None


def _has_abnormal_repetition(words: list[str]) -> bool:
    """Detect pathological Whisper decoding loops (e.g., same phrase repeated 4+ times consecutively)."""
    if len(words) < 8:
        return False
    for ngram_len in (1, 2, 3):
        run = 1
        for i in range(ngram_len, len(words), ngram_len):
            if words[i : i + ngram_len] == words[i - ngram_len : i]:
                run += 1
                if (ngram_len == 1 and run >= 5) or (ngram_len >= 2 and run >= 4):
                    return True
            else:
                run = 1
    return False


def validate_english_output(
    text: str,
    is_silent_audio: bool = False,
    avg_logprob: float | None = None,
) -> ValidationResult:
    """Validate that generated output is meaningful English using multiple quality signals."""
    stripped = (text or "").strip()
    if not stripped:
        return ValidationResult(
            is_valid_english=False,
            status="empty",
            detected_scripts=[],
            romanized_hits=[],
            cleaned_text="",
            is_sentence_complete=False,
            user_notice="No speech was detected in the recording.",
        )

    lowered = stripped.lower().strip(".!? ")
    if is_silent_audio or lowered in KNOWN_HALLUCINATIONS:
        return ValidationResult(
            is_valid_english=False,
            status="hallucination_filtered",
            detected_scripts=[],
            romanized_hits=[],
            cleaned_text="",
            is_sentence_complete=False,
            user_notice="No speech was detected in the recording.",
        )

    detected_scripts: list[str] = []
    if TAMIL_RE.search(stripped):
        detected_scripts.append("Tamil")
    if TELUGU_RE.search(stripped):
        detected_scripts.append("Telugu")
    if MALAYALAM_RE.search(stripped):
        detected_scripts.append("Malayalam")
    if DEVANAGARI_RE.search(stripped):
        detected_scripts.append("Devanagari")
    if not detected_scripts and NON_LATIN_LETTER_RE.search(stripped):
        detected_scripts.append("Non-Latin")

    if detected_scripts:
        return ValidationResult(
            is_valid_english=False,
            status="non_english_script",
            detected_scripts=detected_scripts,
            romanized_hits=[],
            cleaned_text=stripped,
            is_sentence_complete=False,
            user_notice="Unable to reliably translate this speech segment.",
        )

    words = re.findall(r"[A-Za-z']+", stripped.lower())
    if _has_abnormal_repetition(words):
        return ValidationResult(
            is_valid_english=False,
            status="abnormal_repetition",
            detected_scripts=[],
            romanized_hits=[],
            cleaned_text=stripped,
            is_sentence_complete=False,
            user_notice="Unable to reliably translate this speech segment.",
        )

    romanized_hits = [w for w in words if w in ROMANIZED_NON_ENGLISH_TOKENS]
    suffix_hits = ROMANIZED_INDIC_SUFFIX_RE.findall(stripped)
    low_conf_signal = avg_logprob is not None and avg_logprob < -1.05
    total_romanized = len(romanized_hits) + len(suffix_hits)

    # Combine multiple signals so legitimate names/loanwords are not falsely rejected
    if words and (
        len(romanized_hits) >= 2
        or (len(words) <= 6 and total_romanized >= 1)
        or (len(suffix_hits) >= 1 and (low_conf_signal or len(suffix_hits) >= 2 or len(words) <= 10))
    ):
        return ValidationResult(
            is_valid_english=False,
            status="romanized_non_english",
            detected_scripts=[],
            romanized_hits=romanized_hits + suffix_hits,
            cleaned_text=stripped,
            is_sentence_complete=False,
            user_notice="Unable to reliably translate this speech segment.",
        )

    is_complete = stripped[-1] in ".!?"
    return ValidationResult(
        is_valid_english=True,
        status="valid",
        detected_scripts=[],
        romanized_hits=[],
        cleaned_text=stripped,
        is_sentence_complete=is_complete,
        user_notice=None,
    )
