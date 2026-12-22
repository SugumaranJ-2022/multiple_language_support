from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import numpy as np

from app.core.config import SupportedWhisperModel, settings
from app.core.logging import logger
from app.services.english_validator import validate_english_output
from app.services.fallback_translator import fallback_translator, has_native_indic_script
from app.services.language_detector import LanguageMetadata, build_language_metadata
from app.services.model_manager import model_manager
from app.services.text_processor import count_words_and_chars, normalize_english_text

SUPPORTED_LANG_CODES = {"en", "ta", "te", "ml", "hi"}


@dataclass
class TranscribedSegment:
    segment_index: int
    start_time: float
    end_time: float
    detected_language: str
    language_probability: float | None
    original_text: str
    avg_logprob: float | None = None


@dataclass
class SourceTranscriptionResult:
    original_text: str
    segments: list[TranscribedSegment]
    language_metadata: LanguageMetadata
    audio_duration_seconds: float
    processing_time_ms: float
    model_name: str
    model_device: str
    status: str  # completed | no_speech


@dataclass
class TranslatedSegment:
    segment_index: int
    start_time: float
    end_time: float
    detected_language: str
    language_probability: float | None
    english_text: str
    validation_status: str
    is_final: bool = True
    user_notice: str | None = None


@dataclass
class SpeechTranslationResult:
    english_text: str
    segments: list[TranslatedSegment]
    language_metadata: LanguageMetadata
    audio_duration_seconds: float
    processing_time_ms: float
    model_name: str
    model_device: str
    word_count: int
    character_count: int
    status: str  # completed | no_speech | partial_warning


class SpeechEngine:
    """Dual-stage Faster-Whisper + NLLB-200 speech recognition and English translation engine."""

    async def transcribe_source_audio(
        self,
        samples: np.ndarray,
        duration_seconds: float,
        is_silent: bool = False,
        language_override: str | None = None,
        vad_enabled: bool | None = None,
        vad_threshold: float | None = None,
        silence_duration_ms: int | None = None,
        model_name: SupportedWhisperModel | None = None,
        beam_size: int | None = None,
        initial_prompt: str | None = None,
    ) -> SourceTranscriptionResult:
        """Stage 1: Transcribe audio in its original spoken language (Tamil, Telugu, Malayalam, Hindi, English)."""
        if is_silent:
            return SourceTranscriptionResult(
                original_text="",
                segments=[],
                language_metadata=build_language_metadata([], None),
                audio_duration_seconds=round(duration_seconds, 2),
                processing_time_ms=0.0,
                model_name=model_manager.get_status().model_name,
                model_device=model_manager.get_status().device,
                status="no_speech",
            )

        model = await model_manager.ensure_loaded(model_name=model_name)
        use_vad = settings.VAD_ENABLED if vad_enabled is None else vad_enabled
        use_threshold = settings.VAD_THRESHOLD if vad_threshold is None else vad_threshold
        use_silence_ms = settings.SILENCE_ENDPOINT_MS if silence_duration_ms is None else silence_duration_ms
        lang_param = None if not language_override or language_override == "auto" else language_override

        use_beam = beam_size if beam_size is not None else settings.BEAM_SIZE
        async with model_manager.inference_semaphore:
            return await asyncio.to_thread(
                self._run_source_transcribe_sync,
                model,
                samples,
                duration_seconds,
                lang_param,
                use_vad,
                use_threshold,
                use_silence_ms,
                use_beam,
                initial_prompt,
            )

    def _run_source_transcribe_sync(
        self,
        model,
        samples: np.ndarray,
        duration_seconds: float,
        lang_param: str | None,
        vad_enabled: bool,
        vad_threshold: float,
        silence_duration_ms: int,
        beam_size: int,
        initial_prompt: str | None = None,
    ) -> SourceTranscriptionResult:
        start_time = time.perf_counter()
        vad_params = (
            {
                "threshold": vad_threshold,
                "min_speech_duration_ms": 100,
                "min_silence_duration_ms": silence_duration_ms,
                "speech_pad_ms": settings.SPEECH_PADDING_MS,
            }
            if vad_enabled
            else None
        )

        segments_gen, info = model.transcribe(
            samples,
            task="transcribe",
            language=lang_param,
            multilingual=True if (lang_param is None and beam_size > 1) else False,
            word_timestamps=False,
            vad_filter=vad_enabled,
            vad_parameters=vad_params,
            beam_size=beam_size,
            temperature=0.0,
            repetition_penalty=1.10,
            no_repeat_ngram_size=3,
            initial_prompt=initial_prompt,
            condition_on_previous_text=False,
            no_speech_threshold=0.80,
            log_prob_threshold=-1.2,
        )
        raw_segments = list(segments_gen)

        if not raw_segments and vad_enabled:
            segments_gen, info = model.transcribe(
                samples,
                task="transcribe",
                language=lang_param,
                multilingual=True if (lang_param is None and beam_size > 1) else False,
                word_timestamps=False,
                vad_filter=False,
                beam_size=beam_size,
                temperature=0.0,
                repetition_penalty=1.10,
                no_repeat_ngram_size=3,
                initial_prompt=initial_prompt,
                condition_on_previous_text=False,
                no_speech_threshold=0.75,
            )
            raw_segments = list(segments_gen)

        raw_global_lang = getattr(info, "language", None) or "unknown"
        global_lang = raw_global_lang if raw_global_lang in SUPPORTED_LANG_CODES else "uncertain"
        global_prob = getattr(info, "language_probability", None)
        detected_codes: list[str] = []
        transcribed_segments: list[TranscribedSegment] = []
        texts: list[str] = []

        for idx, seg in enumerate(raw_segments):
            txt = (seg.text or "").strip()
            if not txt:
                continue
            seg_lang = global_lang
            seg_prob = global_prob

            if seg_lang not in ("unknown", "uncertain") and seg_lang not in detected_codes:
                detected_codes.append(seg_lang)

            texts.append(txt)
            transcribed_segments.append(
                TranscribedSegment(
                    segment_index=idx,
                    start_time=round(float(seg.start), 2),
                    end_time=round(float(seg.end), 2),
                    detected_language=seg_lang,
                    language_probability=round(float(seg_prob), 3) if seg_prob is not None else None,
                    original_text=txt,
                    avg_logprob=getattr(seg, "avg_logprob", None),
                )
            )

        if not detected_codes and global_lang not in ("unknown", "uncertain"):
            detected_codes.append(global_lang)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        status_info = model_manager.get_status()
        combined = " ".join(texts).strip()
        return SourceTranscriptionResult(
            original_text=combined,
            segments=transcribed_segments,
            language_metadata=build_language_metadata(detected_codes, global_prob),
            audio_duration_seconds=round(duration_seconds, 2),
            processing_time_ms=elapsed_ms,
            model_name=status_info.model_name,
            model_device=status_info.device,
            status="completed" if combined else "no_speech",
        )

    async def translate_text_or_audio(
        self,
        original_text: str,
        detected_lang: str,
        samples: np.ndarray | None = None,
        grammar_correction: bool = False,
        enable_fallback: bool = True,
    ) -> tuple[str, str]:
        """
        Stage 2: Translate to English.
        - Pure English -> reuse directly.
        - Finalized audio slices with mixed/Indic speech -> Whisper task='translate' validated by english_validator,
          falling back to local NLLB-200 on original_text if Whisper output is untranslated/Romanized.
        - Text-only / partial slices -> local NLLB-200 on original_text.
        """
        stripped = (original_text or "").strip()
        if not stripped:
            return "", "empty"

        val_direct = validate_english_output(stripped)
        if detected_lang == "en" and val_direct.is_valid_english:
            return normalize_english_text(val_direct.cleaned_text, grammar_correction=grammar_correction), "valid"

        # Prefer non-blocking local NLLB-200 first when text is in a matching native Indic script
        # (or for text-only partials) so Stage 2 does not contend for Whisper's inference semaphore.
        nllb_attempted = False
        if (
            enable_fallback
            and fallback_translator.is_available()
            and (samples is None or has_native_indic_script(stripped, detected_lang))
        ):
            nllb_attempted = True
            fb = await asyncio.to_thread(fallback_translator.translate_to_english, stripped, detected_lang)
            if fb.available and fb.translated_text:
                fb_val = validate_english_output(fb.translated_text)
                if fb_val.is_valid_english:
                    return (
                        normalize_english_text(fb_val.cleaned_text, grammar_correction=grammar_correction),
                        "valid",
                    )

        # Fallback to Whisper task='translate' when audio is available and NLLB was skipped
        # (e.g., script mismatch such as Telugu/Malayalam transcribed in Devanagari) or failed.
        if samples is not None and len(samples) >= int(0.3 * settings.SAMPLE_RATE):
            model = await model_manager.ensure_loaded()
            async with model_manager.inference_semaphore:
                alt_text = await asyncio.to_thread(self._direct_whisper_translate_sync, model, samples)
            alt_val = validate_english_output(alt_text)
            if alt_val.is_valid_english:
                return (
                    normalize_english_text(alt_val.cleaned_text, grammar_correction=grammar_correction),
                    "valid",
                )

        if not nllb_attempted and enable_fallback and fallback_translator.is_available():
            fb = await asyncio.to_thread(fallback_translator.translate_to_english, stripped, detected_lang)
            if fb.available and fb.translated_text:
                fb_val = validate_english_output(fb.translated_text)
                if fb_val.is_valid_english:
                    return (
                        normalize_english_text(fb_val.cleaned_text, grammar_correction=grammar_correction),
                        "valid",
                    )

        if val_direct.is_valid_english:
            return normalize_english_text(val_direct.cleaned_text, grammar_correction=grammar_correction), "valid"

        return "Unable to reliably translate this speech segment.", "uncertain"

    @staticmethod
    def _direct_whisper_translate_sync(model, samples: np.ndarray) -> str:
        segs, _ = model.transcribe(
            samples,
            task="translate",
            language=None,
            multilingual=True,
            word_timestamps=False,
            vad_filter=False,
            beam_size=settings.BEAM_SIZE,
            temperature=0.0,
            repetition_penalty=1.10,
            no_repeat_ngram_size=3,
            condition_on_previous_text=False,
        )
        return " ".join((s.text or "").strip() for s in segs).strip()

    async def translate_audio(
        self,
        samples: np.ndarray,
        duration_seconds: float,
        is_silent: bool = False,
        language_override: str | None = None,
        grammar_correction: bool | None = None,
        vad_enabled: bool | None = None,
        vad_threshold: float | None = None,
        silence_duration_ms: int | None = None,
        enable_fallback: bool | None = None,
        model_name: SupportedWhisperModel | None = None,
    ) -> SpeechTranslationResult:
        """Translate float32 16 kHz mono audio samples into validated English text."""
        if is_silent:
            return SpeechTranslationResult(
                english_text="",
                segments=[],
                language_metadata=build_language_metadata([], None),
                audio_duration_seconds=round(duration_seconds, 2),
                processing_time_ms=0.0,
                model_name=model_manager.get_status().model_name,
                model_device=model_manager.get_status().device,
                word_count=0,
                character_count=0,
                status="no_speech",
            )

        model = await model_manager.ensure_loaded(model_name=model_name)
        use_grammar = settings.ENABLE_GRAMMAR_CORRECTION if grammar_correction is None else grammar_correction
        use_vad = settings.VAD_ENABLED if vad_enabled is None else vad_enabled
        use_threshold = settings.VAD_THRESHOLD if vad_threshold is None else vad_threshold
        use_silence_ms = settings.SILENCE_ENDPOINT_MS if silence_duration_ms is None else silence_duration_ms
        use_fallback = settings.ENABLE_FALLBACK_TRANSLATION if enable_fallback is None else enable_fallback
        lang_param = None if not language_override or language_override == "auto" else language_override

        async with model_manager.inference_semaphore:
            return await asyncio.to_thread(
                self._run_inference_sync,
                model,
                samples,
                duration_seconds,
                lang_param,
                use_grammar,
                use_vad,
                use_threshold,
                use_silence_ms,
                use_fallback,
            )

    def _run_inference_sync(
        self,
        model,
        samples: np.ndarray,
        duration_seconds: float,
        lang_param: str | None,
        grammar_correction: bool,
        vad_enabled: bool,
        vad_threshold: float,
        silence_duration_ms: int,
        enable_fallback: bool,
    ) -> SpeechTranslationResult:
        start_time = time.perf_counter()

        vad_params = (
            {
                "threshold": vad_threshold,
                "min_speech_duration_ms": 100,
                "min_silence_duration_ms": silence_duration_ms,
                "speech_pad_ms": settings.SPEECH_PADDING_MS,
            }
            if vad_enabled
            else None
        )

        segments_gen, info = model.transcribe(
            samples,
            task="translate",
            language=lang_param,
            multilingual=True if lang_param is None else False,
            vad_filter=vad_enabled,
            vad_parameters=vad_params,
            beam_size=settings.BEAM_SIZE,
            temperature=0.0,
            repetition_penalty=1.10,
            no_repeat_ngram_size=3,
            condition_on_previous_text=False,
            no_speech_threshold=0.80,
            log_prob_threshold=-1.2,
        )
        raw_segments = list(segments_gen)

        # If Silero VAD removed all speech on audio that passed RMS non-silence check, retry with VAD off
        if not raw_segments and vad_enabled:
            logger.info("VAD returned empty segments on probable speech; retrying without aggressive VAD.")
            segments_gen, info = model.transcribe(
                samples,
                task="translate",
                language=lang_param,
                multilingual=True if lang_param is None else False,
                vad_filter=False,
                beam_size=settings.BEAM_SIZE,
                temperature=0.0,
                condition_on_previous_text=False,
                no_speech_threshold=0.75,
            )
            raw_segments = list(segments_gen)

        raw_global_lang = getattr(info, "language", None) or "unknown"
        global_lang = raw_global_lang if raw_global_lang in SUPPORTED_LANG_CODES else "uncertain"
        global_prob = getattr(info, "language_probability", None)
        detected_codes: list[str] = []

        translated_segments: list[TranslatedSegment] = []
        valid_texts: list[str] = []
        has_unreliable = False

        for idx, seg in enumerate(raw_segments):
            raw_text = (seg.text or "").strip()
            avg_logprob = getattr(seg, "avg_logprob", None)
            validation = validate_english_output(raw_text, avg_logprob=avg_logprob)

            if validation.status in ("empty", "hallucination_filtered"):
                continue

            seg_lang = global_lang
            seg_prob = global_prob
            if lang_param is None:
                det_lang, det_prob = self._detect_segment_language(model, samples, seg.start, seg.end)
                if det_lang != "unknown":
                    seg_lang = det_lang
                    seg_prob = det_prob

            if seg_lang not in ("unknown", "uncertain") and seg_lang not in detected_codes:
                detected_codes.append(seg_lang)

            if not validation.is_valid_english:
                retried_text = self._retry_segment_translation(model, samples, seg.start, seg.end)
                retry_val = validate_english_output(retried_text)
                if retry_val.is_valid_english:
                    validation = retry_val
                elif enable_fallback:
                    native_text, trans_lang = self._transcribe_segment_source(model, samples, seg.start, seg.end)
                    fb = fallback_translator.translate_to_english(native_text, trans_lang or seg_lang)
                    if fb.available and fb.translated_text:
                        fb_val = validate_english_output(fb.translated_text)
                        if fb_val.is_valid_english:
                            validation = fb_val

                if not validation.is_valid_english:
                    has_unreliable = True
                    translated_segments.append(
                        TranslatedSegment(
                            segment_index=idx,
                            start_time=round(float(seg.start), 2),
                            end_time=round(float(seg.end), 2),
                            detected_language=seg_lang,
                            language_probability=round(float(seg_prob), 3) if seg_prob is not None else None,
                            english_text="Unable to reliably translate this speech segment.",
                            validation_status="uncertain",
                            is_final=True,
                            user_notice=validation.user_notice,
                        )
                    )
                    continue

            normalized = normalize_english_text(validation.cleaned_text, grammar_correction=grammar_correction)
            valid_texts.append(normalized)
            translated_segments.append(
                TranslatedSegment(
                    segment_index=idx,
                    start_time=round(float(seg.start), 2),
                    end_time=round(float(seg.end), 2),
                    detected_language=seg_lang,
                    language_probability=round(float(seg_prob), 3) if seg_prob is not None else None,
                    english_text=normalized,
                    validation_status="valid",
                    is_final=True,
                )
            )

        if not detected_codes and global_lang not in ("unknown", "uncertain"):
            detected_codes.append(global_lang)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        combined_text = " ".join(valid_texts).strip()
        words, chars = count_words_and_chars(combined_text)
        status_info = model_manager.get_status()

        if not translated_segments:
            overall_status = "no_speech"
        elif has_unreliable:
            overall_status = "partial_warning"
        else:
            overall_status = "completed"

        logger.info(
            f"Inference complete: duration={duration_seconds:.2f}s, elapsed={elapsed_ms}ms, "
            f"segments={len(translated_segments)}, langs={detected_codes}, status={overall_status}"
        )

        return SpeechTranslationResult(
            english_text=combined_text,
            segments=translated_segments,
            language_metadata=build_language_metadata(detected_codes, global_prob),
            audio_duration_seconds=round(duration_seconds, 2),
            processing_time_ms=elapsed_ms,
            model_name=status_info.model_name,
            model_device=status_info.device,
            word_count=words,
            character_count=chars,
            status=overall_status,
        )

    @staticmethod
    def _retry_segment_translation(model, full_samples: np.ndarray, start_sec: float, end_sec: float) -> str:
        start_idx = max(0, int((start_sec - 0.15) * settings.SAMPLE_RATE))
        end_idx = min(len(full_samples), int((end_sec + 0.15) * settings.SAMPLE_RATE))
        if end_idx - start_idx < int(0.2 * settings.SAMPLE_RATE):
            return ""
        clip = full_samples[start_idx:end_idx]
        segs, _ = model.transcribe(
            clip,
            task="translate",
            language=None,
            multilingual=True,
            vad_filter=False,
            beam_size=settings.BEAM_SIZE,
            temperature=0.0,
            word_timestamps=False,
            condition_on_previous_text=False,
        )
        return " ".join((s.text or "").strip() for s in segs).strip()

    @staticmethod
    def _transcribe_segment_source(
        model, full_samples: np.ndarray, start_sec: float, end_sec: float
    ) -> tuple[str, str]:
        start_idx = max(0, int((start_sec - 0.15) * settings.SAMPLE_RATE))
        end_idx = min(len(full_samples), int((end_sec + 0.15) * settings.SAMPLE_RATE))
        if end_idx - start_idx < int(0.2 * settings.SAMPLE_RATE):
            return "", "unknown"
        clip = full_samples[start_idx:end_idx]
        segs, info = model.transcribe(
            clip,
            task="transcribe",
            language=None,
            multilingual=True,
            vad_filter=False,
            beam_size=settings.BEAM_SIZE,
            temperature=0.0,
            word_timestamps=False,
            condition_on_previous_text=False,
        )
        text = " ".join((s.text or "").strip() for s in segs).strip()
        lang = getattr(info, "language", None) or "unknown"
        return text, lang

    @staticmethod
    def _detect_segment_language(
        model, full_samples: np.ndarray, start_sec: float, end_sec: float
    ) -> tuple[str, float | None]:
        start_idx = max(0, int(start_sec * settings.SAMPLE_RATE))
        end_idx = min(len(full_samples), int(end_sec * settings.SAMPLE_RATE))
        if end_idx - start_idx < int(0.4 * settings.SAMPLE_RATE):
            return "unknown", None
        clip = full_samples[start_idx:end_idx]
        try:
            lang, prob, all_probs = model.detect_language(clip)
            if lang in SUPPORTED_LANG_CODES:
                return lang, float(prob)
            # Only accept a supported language if it has meaningful probability; otherwise mark uncertain
            for code, p in all_probs:
                if code in SUPPORTED_LANG_CODES and p >= 0.15:
                    return code, float(p)
            return "uncertain", float(prob)
        except Exception:
            return "unknown", None


speech_engine = SpeechEngine()
