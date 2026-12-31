from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from app.core.config import settings
from app.core.logging import logger, request_id_ctx
from app.services.metrics import CpuWindowSampler, get_system_ram_mb
from app.services.model_manager import model_manager
from app.services.nllb_translation_service import EnglishTranslationOutput, nllb_translation_service
from app.services.routing_policy import AudioSignals, RoutingDecision, WhisperTier, routing_policy
from app.services.speech_engine import SourceTranscriptionResult, speech_engine
from app.services.transcription_quality_service import (
    TranscriptionQualityAssessment,
    transcription_quality_service,
)

MAX_RECOGNITION_ATTEMPTS = 2


def compute_audio_signals(
    samples: np.ndarray,
    duration_seconds: float,
    rms_level: float,
    peak_level: float,
    is_silent: bool,
    is_clipped: bool,
) -> AudioSignals:
    """Compute lightweight SNR and speech-activity signals from 16 kHz mono float32 audio."""
    if samples.size == 0 or is_silent:
        return AudioSignals(
            duration_seconds=duration_seconds,
            rms_level=rms_level,
            peak_level=peak_level,
            snr_db_estimate=0.0,
            speech_activity_ratio=0.0,
            is_silent=True,
            is_clipped=is_clipped,
        )

    frame_len = max(160, int(0.02 * settings.SAMPLE_RATE))
    trimmed = samples[: (samples.size // frame_len) * frame_len]
    if trimmed.size >= frame_len:
        frames = trimmed.reshape(-1, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        noise_floor = float(np.percentile(frame_rms, 15)) + 1e-6
        speech_level = float(np.percentile(frame_rms, 85)) + 1e-6
        snr_db = float(20.0 * np.log10(speech_level / noise_floor))
        active_ratio = float(np.mean(frame_rms > max(0.006, noise_floor * 2.0)))
    else:
        snr_db = 15.0 if rms_level > 0.01 else 5.0
        active_ratio = 1.0 if rms_level > 0.01 else 0.0

    return AudioSignals(
        duration_seconds=round(duration_seconds, 2),
        rms_level=round(rms_level, 5),
        peak_level=round(peak_level, 5),
        snr_db_estimate=round(max(0.0, min(60.0, snr_db)), 2),
        speech_activity_ratio=round(active_ratio, 3),
        is_silent=is_silent,
        is_clipped=is_clipped,
    )


@dataclass
class OrchestrationResult:
    correlation_id: str
    english_text: str
    source_text: str
    detected_language: str
    language_probability: float | None
    selected_model: WhisperTier
    initial_model: WhisperTier
    model_selection_reason: str
    retry_triggered: bool
    retry_reason: str | None
    quality_assessment: TranscriptionQualityAssessment
    translation: EnglishTranslationOutput | None
    audio_signals: AudioSignals
    lifecycle_steps: list[str]
    transcription_ms: float
    translation_ms: float
    total_duration_ms: float
    status: str  # completed | no_speech | translation_failed


class IntelligentModelOrchestrator:
    """Multi-signal orchestrator dynamically routing between Whisper Base INT8, Small INT8, and NLLB-200."""

    async def process_audio(
        self,
        samples: np.ndarray,
        duration_seconds: float,
        rms_level: float,
        peak_level: float,
        is_silent: bool,
        is_clipped: bool,
        prefer_low_latency: bool = False,
        translate_to_english: bool = True,
    ) -> OrchestrationResult:
        t_start = time.perf_counter()
        cpu_sampler = CpuWindowSampler()
        corr_id = request_id_ctx.get()
        if corr_id in ("-", "", None):
            corr_id = str(uuid.uuid4())[:8]

        steps = ["Audio received", "Audio preprocessing", "Evaluating audio"]
        audio_sig = compute_audio_signals(
            samples=samples,
            duration_seconds=duration_seconds,
            rms_level=rms_level,
            peak_level=peak_level,
            is_silent=is_silent,
            is_clipped=is_clipped,
        )

        if audio_sig.is_silent:
            steps.append("Completed")
            empty_q = transcription_quality_service.evaluate("", duration_seconds, "unknown", is_silent_audio=True)
            return OrchestrationResult(
                correlation_id=corr_id,
                english_text="",
                source_text="",
                detected_language="unknown",
                language_probability=None,
                selected_model="base",
                initial_model="base",
                model_selection_reason="No speech detected in audio.",
                retry_triggered=False,
                retry_reason=None,
                quality_assessment=empty_q,
                translation=None,
                audio_signals=audio_sig,
                lifecycle_steps=steps,
                transcription_ms=0.0,
                translation_ms=0.0,
                total_duration_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                status="no_speech",
            )

        steps.append("Detecting language")
        _, avail_ram_mb = get_system_ram_mb()

        # Initial routing decision from audio + runtime signals
        steps.append("Selecting Whisper model")
        decision: RoutingDecision = routing_policy.select_initial_model(
            audio=audio_sig,
            detected_language=None,
            language_probability=None,
            available_ram_mb=avail_ram_mb,
            prefer_low_latency=prefer_low_latency,
        )
        initial_model: WhisperTier = decision.selected_model
        active_model: WhisperTier = initial_model
        reason = decision.reason

        # Attempt 1: Transcribe with selected Whisper model
        steps.append("Transcribing speech")
        t_stt = time.perf_counter()
        stt_res = await self._transcribe_with_model(active_model, samples, duration_seconds)
        avg_logprob = self._mean_logprob(stt_res)

        steps.append("Evaluating recognition quality")
        assessment = transcription_quality_service.evaluate(
            text=stt_res.original_text,
            audio_duration_seconds=duration_seconds,
            detected_language=stt_res.language_metadata.primary_language,
            avg_logprob=avg_logprob,
            is_silent_audio=(stt_res.status == "no_speech"),
        )

        # Bounded Retry (max 2 attempts): switch to alternative Whisper model if justified
        retry_triggered = False
        retry_reason: str | None = None
        if assessment.retry_recommended and MAX_RECOGNITION_ATTEMPTS >= 2 and assessment.classification != "no_speech":
            alt_model: WhisperTier = decision.alternative_model
            retry_triggered = True
            retry_reason = assessment.explanation
            steps.append("Retrying with alternative model")

            alt_res = await self._transcribe_with_model(alt_model, samples, duration_seconds)
            alt_assessment = transcription_quality_service.evaluate(
                text=alt_res.original_text,
                audio_duration_seconds=duration_seconds,
                detected_language=alt_res.language_metadata.primary_language,
                avg_logprob=self._mean_logprob(alt_res),
                is_silent_audio=(alt_res.status == "no_speech"),
            )
            if alt_assessment.quality_score > assessment.quality_score and alt_res.original_text.strip():
                stt_res = alt_res
                assessment = alt_assessment
                active_model = alt_model
                reason = f"Switched from Whisper {initial_model} to {alt_model}: higher heuristic quality ({alt_assessment.quality_score})."
            else:
                reason = f"{reason} (Retained {active_model} after comparing with {alt_model}.)"

        transcription_ms = round((time.perf_counter() - t_stt) * 1000.0, 2)
        detected_lang = stt_res.language_metadata.primary_language
        lang_prob = stt_res.language_metadata.confidence

        translation_out: EnglishTranslationOutput | None = None
        translation_ms = 0.0
        english_text = ""
        final_status = "completed"

        if stt_res.status == "no_speech" or not stt_res.original_text.strip():
            final_status = "no_speech"
        elif translate_to_english:
            steps.append("Translating through NLLB")
            steps.append("Validating English output")
            translation_out = await asyncio.to_thread(
                nllb_translation_service.translate_to_english,
                stt_res.original_text,
                detected_lang,
            )
            translation_ms = translation_out.translation_ms
            if translation_out.is_valid_english:
                english_text = translation_out.english_text
            else:
                final_status = "translation_failed"

        steps.append("Completed")
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        from app.services.metrics import orchestrator_metrics

        orchestrator_metrics.record_request(
            selected_model=active_model,
            retry_triggered=retry_triggered,
            transcription_ms=transcription_ms,
            translation_ms=translation_ms,
            total_ms=total_ms,
            success=(final_status != "translation_failed"),
            cpu_percent=cpu_sampler.sample_percent(),
        )
        logger.info(
            f"Orchestrator corr={corr_id} model={active_model} initial={initial_model} "
            f"retry={retry_triggered} lang={detected_lang} status={final_status} total_ms={total_ms}"
        )

        return OrchestrationResult(
            correlation_id=corr_id,
            english_text=english_text,
            source_text=stt_res.original_text,
            detected_language=detected_lang,
            language_probability=lang_prob,
            selected_model=active_model,
            initial_model=initial_model,
            model_selection_reason=reason,
            retry_triggered=retry_triggered,
            retry_reason=retry_reason,
            quality_assessment=assessment,
            translation=translation_out,
            audio_signals=audio_sig,
            lifecycle_steps=steps,
            transcription_ms=transcription_ms,
            translation_ms=translation_ms,
            total_duration_ms=total_ms,
            status=final_status,
        )

    async def process_audio_with_tier(
        self,
        tier: WhisperTier,
        samples: np.ndarray,
        duration_seconds: float,
        rms_level: float,
        peak_level: float,
        is_silent: bool,
        is_clipped: bool,
    ) -> OrchestrationResult:
        """Dedicated single-model pipeline: Whisper (tiny|base|small) -> NLLB-200 English-only."""
        t_start = time.perf_counter()
        cpu_sampler = CpuWindowSampler()
        corr_id = request_id_ctx.get()
        if corr_id in ("-", "", None):
            corr_id = str(uuid.uuid4())[:8]

        audio_sig = compute_audio_signals(samples, duration_seconds, rms_level, peak_level, is_silent, is_clipped)
        steps = ["Audio received", "Audio preprocessing", f"Transcribing with Whisper {tier.title()} INT8"]
        if audio_sig.is_silent:
            empty_q = transcription_quality_service.evaluate("", duration_seconds, "unknown", is_silent_audio=True)
            return OrchestrationResult(
                correlation_id=corr_id,
                english_text="",
                source_text="",
                detected_language="unknown",
                language_probability=None,
                selected_model=tier,
                initial_model=tier,
                model_selection_reason=f"Dedicated Whisper {tier.title()} INT8 module: no speech detected.",
                retry_triggered=False,
                retry_reason=None,
                quality_assessment=empty_q,
                translation=None,
                audio_signals=audio_sig,
                lifecycle_steps=[*steps, "Completed"],
                transcription_ms=0.0,
                translation_ms=0.0,
                total_duration_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                status="no_speech",
            )

        t_stt = time.perf_counter()
        stt_res = await self._transcribe_with_model(tier, samples, duration_seconds)
        transcription_ms = round((time.perf_counter() - t_stt) * 1000.0, 2)
        detected_lang = stt_res.language_metadata.primary_language
        assessment = transcription_quality_service.evaluate(
            text=stt_res.original_text,
            audio_duration_seconds=duration_seconds,
            detected_language=detected_lang,
            avg_logprob=self._mean_logprob(stt_res),
            is_silent_audio=(stt_res.status == "no_speech"),
        )

        translation_out: EnglishTranslationOutput | None = None
        translation_ms = 0.0
        english_text = ""
        final_status = "completed"
        if stt_res.status == "no_speech" or not stt_res.original_text.strip():
            final_status = "no_speech"
        else:
            steps.extend(["Translating through NLLB-200 Distilled", "Validating English output"])
            translation_out = await asyncio.to_thread(
                nllb_translation_service.translate_to_english,
                stt_res.original_text,
                detected_lang,
            )
            translation_ms = translation_out.translation_ms
            if translation_out.is_valid_english:
                english_text = translation_out.english_text
            else:
                final_status = "translation_failed"

        steps.append("Completed")
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        from app.services.metrics import orchestrator_metrics

        orchestrator_metrics.record_request(
            selected_model=tier,
            retry_triggered=False,
            transcription_ms=transcription_ms,
            translation_ms=translation_ms,
            total_ms=total_ms,
            success=(final_status != "translation_failed"),
            cpu_percent=cpu_sampler.sample_percent(),
        )
        return OrchestrationResult(
            correlation_id=corr_id,
            english_text=english_text,
            source_text=stt_res.original_text,
            detected_language=detected_lang,
            language_probability=stt_res.language_metadata.confidence,
            selected_model=tier,
            initial_model=tier,
            model_selection_reason=f"Dedicated Whisper {tier.title()} INT8 -> NLLB-200 Distilled (English-only).",
            retry_triggered=False,
            retry_reason=None,
            quality_assessment=assessment,
            translation=translation_out,
            audio_signals=audio_sig,
            lifecycle_steps=steps,
            transcription_ms=transcription_ms,
            translation_ms=translation_ms,
            total_duration_ms=total_ms,
            status=final_status,
        )

    async def process_audio_auto_best_three(
        self,
        samples: np.ndarray,
        duration_seconds: float,
        rms_level: float,
        peak_level: float,
        is_silent: bool,
        is_clipped: bool,
    ) -> tuple[OrchestrationResult, list[dict]]:
        """Module 4: Evaluate Whisper Tiny, Base, and Small INT8, pick the best output, translate via NLLB-200."""
        t_start = time.perf_counter()
        cpu_sampler = CpuWindowSampler()
        corr_id = request_id_ctx.get()
        if corr_id in ("-", "", None):
            corr_id = str(uuid.uuid4())[:8]

        audio_sig = compute_audio_signals(samples, duration_seconds, rms_level, peak_level, is_silent, is_clipped)
        if audio_sig.is_silent:
            empty_q = transcription_quality_service.evaluate("", duration_seconds, "unknown", is_silent_audio=True)
            res = OrchestrationResult(
                correlation_id=corr_id,
                english_text="",
                source_text="",
                detected_language="unknown",
                language_probability=None,
                selected_model="base",
                initial_model="tiny",
                model_selection_reason="Auto-Best (Tiny/Base/Small): no speech detected.",
                retry_triggered=False,
                retry_reason=None,
                quality_assessment=empty_q,
                translation=None,
                audio_signals=audio_sig,
                lifecycle_steps=["Audio received", "Evaluating audio", "Completed"],
                transcription_ms=0.0,
                translation_ms=0.0,
                total_duration_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                status="no_speech",
            )
            return res, []

        candidates: list[tuple[WhisperTier, SourceTranscriptionResult, TranscriptionQualityAssessment, float]] = []
        comparison: list[dict] = []
        tie_bonus = {"small": 0.02, "base": 0.01, "tiny": 0.0}

        t_stt_all = time.perf_counter()
        for tier in ("tiny", "base", "small"):
            t_one = time.perf_counter()
            stt_res = await self._transcribe_with_model(tier, samples, duration_seconds)
            elapsed_ms = round((time.perf_counter() - t_one) * 1000.0, 2)
            q = transcription_quality_service.evaluate(
                text=stt_res.original_text,
                audio_duration_seconds=duration_seconds,
                detected_language=stt_res.language_metadata.primary_language,
                avg_logprob=self._mean_logprob(stt_res),
                is_silent_audio=(stt_res.status == "no_speech"),
            )
            candidates.append((tier, stt_res, q, elapsed_ms))
            comparison.append(
                {
                    "model": tier,
                    "quality_score": q.quality_score,
                    "classification": q.classification,
                    "detected_language": stt_res.language_metadata.primary_language,
                    "transcription_ms": elapsed_ms,
                    "has_text": bool(stt_res.original_text.strip()),
                }
            )
        transcription_ms = round((time.perf_counter() - t_stt_all) * 1000.0, 2)

        best_tier, best_stt, best_q, _ = max(
            candidates,
            key=lambda item: (
                1 if item[2].classification != "no_speech" and bool(item[1].original_text.strip()) else 0,
                item[2].quality_score + tie_bonus[item[0]],
            ),
        )
        detected_lang = best_stt.language_metadata.primary_language
        translation_out: EnglishTranslationOutput | None = None
        translation_ms = 0.0
        english_text = ""
        final_status = "completed"

        if best_stt.status == "no_speech" or not best_stt.original_text.strip():
            final_status = "no_speech"
        else:
            translation_out = await asyncio.to_thread(
                nllb_translation_service.translate_to_english,
                best_stt.original_text,
                detected_lang,
            )
            translation_ms = translation_out.translation_ms
            if translation_out.is_valid_english:
                english_text = translation_out.english_text
            else:
                final_status = "translation_failed"

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        from app.services.metrics import orchestrator_metrics

        orchestrator_metrics.record_request(
            selected_model=best_tier,
            retry_triggered=(best_tier != "tiny"),
            transcription_ms=transcription_ms,
            translation_ms=translation_ms,
            total_ms=total_ms,
            success=(final_status != "translation_failed"),
            cpu_percent=cpu_sampler.sample_percent(),
        )
        res = OrchestrationResult(
            correlation_id=corr_id,
            english_text=english_text,
            source_text=best_stt.original_text,
            detected_language=detected_lang,
            language_probability=best_stt.language_metadata.confidence,
            selected_model=best_tier,
            initial_model="tiny",
            model_selection_reason=(
                f"Auto-Best evaluated Tiny, Base, and Small INT8; selected Whisper {best_tier.title()} INT8 "
                f"(quality={best_q.quality_score}) -> NLLB-200 Distilled."
            ),
            retry_triggered=(best_tier != "tiny"),
            retry_reason=None,
            quality_assessment=best_q,
            translation=translation_out,
            audio_signals=audio_sig,
            lifecycle_steps=[
                "Audio received",
                "Evaluating Whisper Tiny, Base & Small INT8",
                f"Selected best model: Whisper {best_tier.title()} INT8",
                "Translating through NLLB-200 Distilled",
                "Validating English output",
                "Completed",
            ],
            transcription_ms=transcription_ms,
            translation_ms=translation_ms,
            total_duration_ms=total_ms,
            status=final_status,
        )
        return res, comparison

    async def _transcribe_with_model(
        self,
        target: WhisperTier,
        samples: np.ndarray,
        duration_seconds: float,
    ) -> SourceTranscriptionResult:
        with model_manager.use_model(target):
            return await speech_engine.transcribe_source_audio(
                samples=samples,
                duration_seconds=duration_seconds,
                is_silent=False,
                model_name=target,
                detect_sliding_window=False,
            )

    @staticmethod
    def _mean_logprob(res: SourceTranscriptionResult) -> float | None:
        probs = [seg.avg_logprob for seg in res.segments if seg.avg_logprob is not None]
        if not probs:
            return None
        return round(sum(probs) / len(probs), 3)


orchestrator = IntelligentModelOrchestrator()
