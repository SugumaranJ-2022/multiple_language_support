from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

WhisperTier = Literal["tiny", "base", "small"]

# Preserved Phase 6.2 / Phase 7 measured WER benchmarks (not universal guarantees)
BENCHMARK_WER_PRIORS: dict[str, dict[str, float | str]] = {
    "en": {"base_wer": 12.64, "small_wer": 17.72, "preferred": "base"},
    "ta": {"base_wer": 94.31, "small_wer": 71.57, "preferred": "small"},
    "te": {"base_wer": 102.56, "small_wer": 100.00, "preferred": "small"},
    "ml": {"base_wer": 105.59, "small_wer": 105.13, "preferred": "small"},
    "hi": {"base_wer": 101.52, "small_wer": 53.27, "preferred": "small"},
    "overall": {"base_wer": 83.33, "small_wer": 69.54, "preferred": "small"},
}


@dataclass
class AudioSignals:
    duration_seconds: float
    rms_level: float
    peak_level: float
    snr_db_estimate: float
    speech_activity_ratio: float
    is_silent: bool
    is_clipped: bool


@dataclass
class RoutingDecision:
    selected_model: WhisperTier
    alternative_model: WhisperTier
    path_type: Literal["fast", "accuracy"]
    reason: str
    signals_used: dict = field(default_factory=dict)


class RoutingPolicy:
    """Configuration-driven, benchmark-informed Whisper Base vs Small routing policy."""

    def __init__(
        self,
        min_snr_for_fast_path_db: float = 10.0,
        min_speech_ratio_for_fast_path: float = 0.20,
        low_ram_threshold_mb: float = 1500.0,
    ) -> None:
        self.min_snr_for_fast_path_db = min_snr_for_fast_path_db
        self.min_speech_ratio_for_fast_path = min_speech_ratio_for_fast_path
        self.low_ram_threshold_mb = low_ram_threshold_mb

    def select_initial_model(
        self,
        audio: AudioSignals,
        detected_language: str | None = None,
        language_probability: float | None = None,
        available_ram_mb: float = 0.0,
        prefer_low_latency: bool = False,
    ) -> RoutingDecision:
        lang = (detected_language or "unknown").split("-")[0].lower()
        prior = BENCHMARK_WER_PRIORS.get(lang, BENCHMARK_WER_PRIORS["overall"])
        preferred = str(prior["preferred"])
        lang_prob_ok = language_probability is None or language_probability >= 0.60

        audio_is_clear = (
            not audio.is_clipped
            and audio.snr_db_estimate >= self.min_snr_for_fast_path_db
            and audio.speech_activity_ratio >= self.min_speech_ratio_for_fast_path
        )
        ram_constrained = available_ram_mb > 0 and available_ram_mb < self.low_ram_threshold_mb

        # Resource-constrained laptops favor Base to prevent memory pressure
        if ram_constrained:
            return RoutingDecision(
                selected_model="base",
                alternative_model="small",
                path_type="fast",
                reason="Whisper Base automatically selected: fast recognition path (low available RAM).",
                signals_used={"lang": lang, "available_ram_mb": available_ram_mb, "audio_clear": audio_is_clear},
            )

        # Challenging audio -> Small accuracy path
        if not audio_is_clear:
            return RoutingDecision(
                selected_model="small",
                alternative_model="base",
                path_type="accuracy",
                reason="Whisper Small automatically selected: accuracy-oriented recognition path (challenging audio signals).",
                signals_used={"lang": lang, "snr_db": audio.snr_db_estimate, "clipped": audio.is_clipped},
            )

        # Clear English or explicit low-latency clear speech -> Base fast path
        if (preferred == "base" and lang_prob_ok) or (prefer_low_latency and audio_is_clear):
            return RoutingDecision(
                selected_model="base",
                alternative_model="small",
                path_type="fast",
                reason="Whisper Base automatically selected: fast recognition path.",
                signals_used={"lang": lang, "lang_prob": language_probability, "snr_db": audio.snr_db_estimate},
            )

        # Indic or uncertain/unbenchmarked languages -> Small accuracy path
        return RoutingDecision(
            selected_model="small",
            alternative_model="base",
            path_type="accuracy",
            reason="Whisper Small automatically selected: accuracy-oriented recognition path.",
            signals_used={"lang": lang, "lang_prob": language_probability, "preferred": preferred},
        )


routing_policy = RoutingPolicy()
