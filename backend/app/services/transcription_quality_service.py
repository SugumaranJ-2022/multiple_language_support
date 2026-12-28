from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from app.utils.language_registry import detect_script_language

QualityClass = Literal["good", "acceptable", "poor", "no_speech"]


@dataclass
class TranscriptionQualityAssessment:
    quality_score: float  # Heuristic 0.0..1.0 (NOT ground-truth WER/accuracy)
    classification: QualityClass
    indicators: dict = field(default_factory=dict)
    retry_recommended: bool = False
    explanation: str = ""


class TranscriptionQualityService:
    """Independent heuristic evaluator for Whisper decoding and transcript reliability."""

    def evaluate(
        self,
        text: str,
        audio_duration_seconds: float,
        detected_language: str,
        avg_logprob: float | None = None,
        no_speech_prob: float | None = None,
        is_silent_audio: bool = False,
    ) -> TranscriptionQualityAssessment:
        stripped = (text or "").strip()
        words = stripped.split()
        word_count = len(words)

        if is_silent_audio or (not stripped and (no_speech_prob is not None and no_speech_prob >= 0.80)):
            return TranscriptionQualityAssessment(
                quality_score=0.0,
                classification="no_speech",
                indicators={"word_count": 0, "no_speech_prob": no_speech_prob, "is_silent_audio": is_silent_audio},
                retry_recommended=False,
                explanation="No speech detected in audio; retry is not justified.",
            )

        if not stripped:
            return TranscriptionQualityAssessment(
                quality_score=0.1,
                classification="poor",
                indicators={"word_count": 0, "avg_logprob": avg_logprob},
                retry_recommended=audio_duration_seconds >= 0.8,
                explanation="Empty transcription despite non-silent audio.",
            )

        score = 0.85
        issues: list[str] = []

        # 1. Decoding logprob check
        if avg_logprob is not None:
            if avg_logprob < -1.25:
                score -= 0.40
                issues.append(f"very_low_logprob({avg_logprob:.2f})")
            elif avg_logprob < -0.85:
                score -= 0.20
                issues.append(f"low_logprob({avg_logprob:.2f})")

        # 2. Repetition loop check (same word 4+ times or repeated bigram)
        repetition_detected = False
        if word_count >= 6:
            lowered = [w.lower() for w in words]
            for i in range(3, len(lowered)):
                if lowered[i] == lowered[i - 1] == lowered[i - 2] == lowered[i - 3]:
                    repetition_detected = True
                    break
            if not repetition_detected and len(lowered) >= 8:
                bigrams = [f"{lowered[i]} {lowered[i + 1]}" for i in range(len(lowered) - 1)]
                for bg in set(bigrams):
                    if bigrams.count(bg) >= 4:
                        repetition_detected = True
                        break
        if repetition_detected:
            score -= 0.45
            issues.append("repetition_loop")

        # 3. Abnormally short output for long speech
        if audio_duration_seconds >= 5.0 and word_count <= 2:
            score -= 0.30
            issues.append("abnormally_short_for_duration")

        # 4. Abnormal character noise (excessive punctuation/symbols)
        alnum_or_indic = sum(1 for ch in stripped if ch.isalnum() or ord(ch) > 127)
        if len(stripped) > 5 and (alnum_or_indic / len(stripped)) < 0.45:
            score -= 0.25
            issues.append("symbol_noise")

        # 5. Script consistency check
        script_lang = detect_script_language(stripped)
        lang_norm = (detected_language or "unknown").split("-")[0].lower()
        if lang_norm in ("ta", "te", "ml", "hi") and script_lang is None and re.search(r"[A-Za-z]{4,}", stripped):
            score -= 0.20
            issues.append("romanized_indic_output")

        score = round(max(0.0, min(1.0, score)), 3)
        if score >= 0.72 and not repetition_detected:
            classification: QualityClass = "good"
            retry = False
        elif score >= 0.48 and not repetition_detected:
            classification = "acceptable"
            retry = False
        else:
            classification = "poor"
            retry = True

        explanation = (
            "Heuristic decoding quality acceptable."
            if not retry
            else f"Heuristic quality insufficient ({', '.join(issues) or 'low_score'}). Switching to alternative model."
        )
        return TranscriptionQualityAssessment(
            quality_score=score,
            classification=classification,
            indicators={
                "word_count": word_count,
                "avg_logprob": avg_logprob,
                "no_speech_prob": no_speech_prob,
                "repetition_detected": repetition_detected,
                "issues": issues,
            },
            retry_recommended=retry,
            explanation=explanation,
        )


transcription_quality_service = TranscriptionQualityService()
