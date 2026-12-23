from __future__ import annotations

import asyncio
import struct
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.core.config import settings
from app.core.security import cleanup_temp_files, create_safe_temp_file
from app.services.audio_processor import decode_pcm16_bytes
from app.services.english_validator import validate_english_output
from app.services.fallback_translator import fallback_translator
from app.services.model_manager import model_manager
from app.services.quality_validator import validate_translation_quality
from app.services.speech_engine import speech_engine
from app.services.text_processor import deduplicate_overlap, normalize_english_text

MAGIC_HEADER = 0x4C56  # 'LV'
MAX_RAM_UNPROCESSED_BYTES = 16000 * 2 * 120  # 2 minutes in RAM (~3.84 MB); overflow spools to disk


def parse_audio_packet(raw: bytes) -> tuple[int | None, bytes]:
    """Extract (sequence_number, pcm16_payload) from framed packet or raw PCM16 bytes."""
    if len(raw) >= 8:
        magic, _flags, seq = struct.unpack_from("<HHI", raw, 0)
        if magic == MAGIC_HEADER:
            return int(seq), raw[8:]
    return None, raw


def find_silence_endpoint_sample(
    pcm_bytes: bytes,
    sample_rate: int,
    min_window_sec: float,
    silence_ms: int,
    padding_ms: int,
) -> int | None:
    """Scan PCM16 bytes after min_window_sec for a natural silence pause of >= silence_ms."""
    total_samples = len(pcm_bytes) // 2
    min_samples = int(min_window_sec * sample_rate)
    if total_samples < min_samples:
        return None

    frame_samples = int(0.05 * sample_rate)  # 50ms analysis frames
    required_silent_frames = max(2, int(silence_ms / 50))
    usable_len = total_samples * 2
    pcm_arr = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0

    start_frame = max(0, (min_samples // frame_samples) - required_silent_frames)
    num_frames = total_samples // frame_samples
    if num_frames <= start_frame:
        return None

    # Estimate adaptive noise floor from the 15th percentile of 50ms frame RMS values
    frame_rms_list = [
        float(np.sqrt(np.mean(np.square(pcm_arr[idx * frame_samples : (idx + 1) * frame_samples]))))
        for idx in range(num_frames)
    ]
    sorted_rms = sorted(frame_rms_list)
    p15_rms = sorted_rms[max(0, int(0.15 * len(sorted_rms)))]
    silence_thresh = max(0.010, min(0.035, p15_rms * 2.2))

    silent_run = 0
    for f_idx in range(start_frame, num_frames):
        rms = frame_rms_list[f_idx]
        if rms < silence_thresh:
            silent_run += 1
            if silent_run >= required_silent_frames:
                pad_samples = int((padding_ms / 1000.0) * sample_rate)
                cut_sample = min(total_samples, (f_idx + 1) * frame_samples + pad_samples // 2)
                if cut_sample >= min_samples:
                    return cut_sample
        else:
            silent_run = 0

    return None


def find_lowest_energy_cut_sample(pcm_bytes: bytes, sample_rate: int, max_window_sec: float) -> int:
    """When continuous speech exceeds max_window_sec without pauses, cut at the quietest 50ms frame in the last 3s."""
    total_samples = len(pcm_bytes) // 2
    max_samples = min(total_samples, int(max_window_sec * sample_rate))
    search_start = max(int(3.0 * sample_rate), max_samples - int(3.0 * sample_rate))
    frame_samples = int(0.05 * sample_rate)

    pcm_arr = np.frombuffer(pcm_bytes[: max_samples * 2], dtype=np.int16).astype(np.float32) / 32768.0
    best_sample = max_samples
    best_rms = float("inf")

    for s in range(search_start, max_samples - frame_samples + 1, frame_samples):
        rms = float(np.sqrt(np.mean(np.square(pcm_arr[s : s + frame_samples]))))
        if rms < best_rms:
            best_rms = rms
            best_sample = s + frame_samples // 2

    return best_sample


@dataclass
class TranslationJob:
    segment_id: str
    revision: int
    original_text: str
    detected_language: str
    confidence: float | None
    samples: np.ndarray | None
    start_time: float
    end_time: float
    is_final: bool


@dataclass
class StreamingSession:
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    protocol_version: str = "2.1"
    state: str = "idle"  # idle | recording | paused | stopping | completed | cancelled
    sequence: int = 0
    segment_counter: int = 0
    partial_revision: int = 0

    # Audio tracking (never discard unprocessed audio)
    unprocessed_buffer: bytearray = field(default_factory=bytearray)
    overlap_tail: bytes = b""
    spool_path: Path | None = None
    spooled_bytes: int = 0
    received_frames: int = 0
    last_rx_seq: int = 0
    gap_count: int = 0
    total_samples_received: int = 0
    processed_samples: int = 0
    finalized_samples: int = 0

    # Independent Dual-Panel Transcript State
    finalized_original_text: str = ""
    preliminary_original_text: str = ""
    finalized_english_text: str = ""
    preliminary_english_text: str = ""
    active_partial_segment_id: str | None = None

    last_partial_at: float = field(default_factory=time.monotonic)
    detected_languages: list[str] = field(default_factory=list)
    uncertain_segments: int = 0

    # Config
    language_override: str | None = None
    target_language: str = "en"
    grammar_correction: bool = settings.ENABLE_GRAMMAR_CORRECTION
    vad_enabled: bool = settings.VAD_ENABLED
    vad_threshold: float = settings.VAD_THRESHOLD
    silence_duration_ms: int = settings.SILENCE_ENDPOINT_MS
    min_window_seconds: float = settings.STREAM_MIN_WINDOW_SECONDS
    preferred_window_seconds: float = settings.STREAM_WINDOW_SECONDS
    max_window_seconds: float = settings.STREAM_MAX_WINDOW_SECONDS
    overlap_seconds: float = settings.STREAM_OVERLAP_SECONDS
    enable_fallback: bool = settings.ENABLE_FALLBACK_TRANSLATION
    beam_size: int = settings.BEAM_SIZE
    enable_partials: bool = True

    created_at: float = field(default_factory=time.monotonic)
    work_event: asyncio.Event = field(default_factory=asyncio.Event)
    step_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    translation_queue: asyncio.Queue[TranslationJob] = field(default_factory=lambda: asyncio.Queue(maxsize=16))

    @property
    def sample_rate(self) -> int:
        return settings.SAMPLE_RATE

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * 2

    @property
    def queued_seconds(self) -> float:
        total_bytes = len(self.unprocessed_buffer) + self.spooled_bytes
        return round(total_bytes / float(self.bytes_per_second), 2)

    def append_packet(self, raw_bytes: bytes) -> dict:
        """Append incoming PCM16 packet, tracking sequence numbers and spooling to disk if backlog grows."""
        seq, pcm_payload = parse_audio_packet(raw_bytes)
        if seq is not None:
            if self.last_rx_seq > 0 and seq > self.last_rx_seq + 1:
                self.gap_count += seq - (self.last_rx_seq + 1)
            self.last_rx_seq = max(self.last_rx_seq, seq)

        self.received_frames += 1
        usable = len(pcm_payload) - (len(pcm_payload) % 2)
        if usable <= 0:
            return self.get_queue_status()

        chunk = pcm_payload[:usable]
        self.total_samples_received += usable // 2

        if self.spooled_bytes > 0 or (len(self.unprocessed_buffer) + usable > MAX_RAM_UNPROCESSED_BYTES):
            if self.spool_path is None:
                self.spool_path = create_safe_temp_file(suffix=".pcm")
            with self.spool_path.open("ab") as f:
                f.write(chunk)
            self.spooled_bytes += usable
        else:
            self.unprocessed_buffer.extend(chunk)

        self.work_event.set()
        return self.get_queue_status()

    def _refill_from_spool(self) -> None:
        if self.spooled_bytes <= 0 or self.spool_path is None or not self.spool_path.exists():
            return
        space = MAX_RAM_UNPROCESSED_BYTES - len(self.unprocessed_buffer)
        if space <= 0:
            return
        with self.spool_path.open("rb") as f:
            data = f.read()
        take = min(space, len(data))
        take -= take % 2
        if take > 0:
            self.unprocessed_buffer.extend(data[:take])
            remainder = data[take:]
            if remainder:
                with self.spool_path.open("wb") as wf:
                    wf.write(remainder)
                self.spooled_bytes = len(remainder)
            else:
                self.spooled_bytes = 0
                cleanup_temp_files([self.spool_path])
                self.spool_path = None

    def get_queue_status(self) -> dict:
        return {
            "type": "audio_ack",
            "session_id": self.session_id,
            "received_frames": self.received_frames,
            "last_rx_seq": self.last_rx_seq,
            "gap_count": self.gap_count,
            "received_samples": self.total_samples_received,
            "processed_samples": self.processed_samples,
            "finalized_samples": self.finalized_samples,
            "queued_seconds": self.queued_seconds,
            "translation_backlog": self.translation_queue.qsize(),
            "state": self.state,
        }

    def cleanup(self) -> None:
        self.unprocessed_buffer.clear()
        self.overlap_tail = b""
        self.spooled_bytes = 0
        cleanup_temp_files([self.spool_path])
        self.spool_path = None

    async def step_transcription(self, is_final_flush: bool = False) -> list[dict]:
        """
        Stage 1: Adaptive speech segmentation + Faster-Whisper task='transcribe'.
        Emits transcription_partial / transcription_final immediately and enqueues Stage 2 translation.
        """
        self._refill_from_spool()
        events: list[dict] = []
        total_unprocessed_samples = len(self.unprocessed_buffer) // 2

        if total_unprocessed_samples == 0:
            if is_final_flush and self.preliminary_original_text:
                committed = deduplicate_overlap(self.finalized_original_text, self.preliminary_original_text)
                if committed:
                    self.finalized_original_text = f"{self.finalized_original_text} {committed}".strip()
                    seg_id = self._next_final_seg_id()
                    ev = self._build_transcription_event(
                        seg_id=seg_id,
                        revision=1,
                        original_text=committed,
                        detected_lang=self.detected_languages[0] if self.detected_languages else "auto",
                        confidence=None,
                        is_final=True,
                        start_s=0.0,
                        end_s=0.0,
                        proc_ms=0.0,
                    )
                    events.append(ev)
                    await self.translation_queue.put(
                        TranslationJob(
                            segment_id=seg_id,
                            revision=1,
                            original_text=committed,
                            detected_language=ev["detected_language"],
                            confidence=None,
                            samples=None,
                            start_time=0.0,
                            end_time=0.0,
                            is_final=True,
                        )
                    )
                self.preliminary_original_text = ""
            return events

        cut_samples: int | None = None
        is_max_cut = False

        if is_final_flush:
            max_s = int(self.max_window_seconds * self.sample_rate)
            cut_samples = min(total_unprocessed_samples, max_s)
        else:
            cut_samples = find_silence_endpoint_sample(
                bytes(self.unprocessed_buffer),
                self.sample_rate,
                self.min_window_seconds,
                self.silence_duration_ms,
                settings.SPEECH_PADDING_MS,
            )
            if cut_samples is None and total_unprocessed_samples >= int(self.max_window_seconds * self.sample_rate):
                cut_samples = find_lowest_energy_cut_sample(
                    bytes(self.unprocessed_buffer),
                    self.sample_rate,
                    self.max_window_seconds,
                )
                is_max_cut = True

        # Preliminary update while continuous speech is still growing
        if cut_samples is None:
            if self.state != "recording" or is_final_flush:
                return events
            now = time.monotonic()
            min_prelim_samples = int(0.9 * self.sample_rate)
            if (
                self.enable_partials
                and not model_manager.inference_semaphore.locked()
                and total_unprocessed_samples >= min_prelim_samples
                and (now - self.last_partial_at) >= 0.9
                and self.queued_seconds < self.max_window_seconds
            ):
                self.last_partial_at = now
                max_preview_bytes = int(2.0 * self.bytes_per_second)
                buf_tail = bytes(self.unprocessed_buffer[-max_preview_bytes:])
                preview_bytes = (self.overlap_tail + buf_tail) if len(buf_tail) < max_preview_bytes else buf_tail
                processed = decode_pcm16_bytes(preview_bytes, sample_rate=self.sample_rate)
                preview_model = await asyncio.to_thread(model_manager.get_preview_model_sync)
                if preview_model is not None:
                    res = await asyncio.to_thread(
                        speech_engine._run_source_transcribe_sync,
                        preview_model,
                        processed.samples,
                        processed.duration_seconds,
                        None if (not self.language_override or self.language_override == "auto") else self.language_override,
                        False,
                        self.vad_threshold,
                        self.silence_duration_ms,
                        1,
                        None,
                        False,
                    )
                else:
                    res = await speech_engine.transcribe_source_audio(
                        samples=processed.samples,
                        duration_seconds=processed.duration_seconds,
                        is_silent=processed.is_silent,
                        language_override=self.language_override,
                        vad_enabled=self.vad_enabled,
                        vad_threshold=self.vad_threshold,
                        silence_duration_ms=self.silence_duration_ms,
                        beam_size=1,
                        detect_sliding_window=False,
                    )
                if res.original_text:
                    hyp = deduplicate_overlap(self.finalized_original_text, res.original_text)
                    if hyp:
                        self._merge_languages(res.language_metadata.detected_languages)
                        primary_lang = res.language_metadata.primary_language
                        conf = res.language_metadata.confidence
                        start_s = round(self.finalized_samples / float(self.sample_rate), 2)
                        end_s = round((self.finalized_samples + total_unprocessed_samples) / float(self.sample_rate), 2)

                        self.preliminary_original_text = hyp
                        if not self.active_partial_segment_id:
                            self.active_partial_segment_id = f"{self.session_id}-partial-{self.segment_counter + 1}"
                        self.partial_revision += 1
                        events.append(
                            self._build_transcription_event(
                                seg_id=self.active_partial_segment_id,
                                revision=self.partial_revision,
                                original_text=hyp,
                                detected_lang=primary_lang,
                                confidence=conf,
                                is_final=False,
                                start_s=start_s,
                                end_s=end_s,
                                proc_ms=res.processing_time_ms,
                            )
                        )
            return events

        # Committed slice at silence endpoint, max window, or final flush
        cut_bytes = cut_samples * 2
        raw_slice = bytes(self.unprocessed_buffer[:cut_bytes])
        del self.unprocessed_buffer[:cut_bytes]

        infer_bytes = self.overlap_tail + raw_slice
        overlap_byte_len = int(self.overlap_seconds * self.sample_rate) * 2
        had_overlap = bool(self.overlap_tail)
        self.overlap_tail = raw_slice[-overlap_byte_len:] if (is_max_cut and not is_final_flush) else b""

        start_s = round(self.processed_samples / float(self.sample_rate), 2)
        self.processed_samples += cut_samples
        end_s = round(self.processed_samples / float(self.sample_rate), 2)

        min_infer_bytes = int(0.1 * self.bytes_per_second) if is_final_flush else int(0.3 * self.bytes_per_second)
        if len(infer_bytes) < min_infer_bytes:
            return events

        prompt_ctx = self.finalized_original_text[-120:].strip() if (had_overlap and self.finalized_original_text) else None
        if settings.ENABLE_CONTEXTUAL_VOCABULARY and settings.CONTEXTUAL_VOCABULARY:
            # Avoid applying prompts on te/ml where prompts can induce repetition loops
            hint = self.detected_languages[0] if self.detected_languages else None
            if hint not in ("te", "ml"):
                vocab = settings.CONTEXTUAL_VOCABULARY.strip()
                prompt_ctx = f"{vocab}. {prompt_ctx}".strip() if prompt_ctx else vocab
        processed = decode_pcm16_bytes(infer_bytes, sample_rate=self.sample_rate)
        # Reuse confident single detected language on short final flush tails (<= 3.0s)
        # to avoid an extra ~3.3s encoder language-detection pass after Stop is clicked.
        effective_lang = self.language_override
        if (
            is_final_flush
            and (not effective_lang or effective_lang == "auto")
            and processed.duration_seconds <= 3.0
            and len(self.detected_languages) == 1
        ):
            effective_lang = self.detected_languages[0]

        if settings.ENABLE_AUTO_MODEL_ROUTING and model_manager.active_engine == "faster_whisper":
            route_hint = effective_lang if (effective_lang and effective_lang != "auto") else (
                self.detected_languages[0] if len(self.detected_languages) == 1 else None
            )
            routed_model, _ = await asyncio.to_thread(model_manager.get_routed_model_sync, route_hint)
            res = await asyncio.to_thread(
                speech_engine._run_source_transcribe_sync,
                routed_model,
                processed.samples,
                processed.duration_seconds,
                None if (not effective_lang or effective_lang == "auto") else effective_lang,
                self.vad_enabled,
                self.vad_threshold,
                self.silence_duration_ms,
                self.beam_size,
                prompt_ctx,
                False,
            )
        else:
            res = await speech_engine.transcribe_source_audio(
                samples=processed.samples,
                duration_seconds=processed.duration_seconds,
                is_silent=processed.is_silent,
                language_override=effective_lang,
                vad_enabled=self.vad_enabled,
                vad_threshold=self.vad_threshold,
                silence_duration_ms=self.silence_duration_ms,
                beam_size=self.beam_size,
                initial_prompt=prompt_ctx,
                detect_sliding_window=False,
            )

        self.finalized_samples = self.processed_samples
        self.preliminary_original_text = ""
        self.active_partial_segment_id = None
        self.partial_revision = 0

        if res.original_text:
            self._merge_languages(res.language_metadata.detected_languages)
            deduped = deduplicate_overlap(self.finalized_original_text, res.original_text)
            if deduped:
                self.finalized_original_text = f"{self.finalized_original_text} {deduped}".strip()
                seg_id = self._next_final_seg_id()
                primary_lang = res.language_metadata.primary_language
                conf = res.language_metadata.confidence
                events.append(
                    self._build_transcription_event(
                        seg_id=seg_id,
                        revision=1,
                        original_text=deduped,
                        detected_lang=primary_lang,
                        confidence=conf,
                        is_final=True,
                        start_s=start_s,
                        end_s=end_s,
                        proc_ms=res.processing_time_ms,
                    )
                )
                # Immediate English bypass: skip translation_queue completely for confirmed English-only segments
                tgt = (self.target_language or "en").split("-")[0].lower()
                if tgt == "en" and primary_lang == "en":
                    val_en = validate_english_output(deduped)
                    if val_en.is_valid_english:
                        en_out = normalize_english_text(
                            val_en.cleaned_text, grammar_correction=self.grammar_correction
                        )
                        deduped_en = deduplicate_overlap(self.finalized_english_text, en_out)
                        if deduped_en:
                            self.finalized_english_text = f"{self.finalized_english_text} {deduped_en}".strip()
                            self.preliminary_english_text = ""
                            self.sequence += 1
                            events.append(
                                {
                                    "type": "translation_final",
                                    "protocol_version": self.protocol_version,
                                    "session_id": self.session_id,
                                    "segment_id": seg_id,
                                    "sequence": self.sequence,
                                    "revision": 1,
                                    "detected_language": "en",
                                    "detected_languages": list(self.detected_languages),
                                    "output_language": self.target_language,
                                    "start_time": start_s,
                                    "end_time": end_s,
                                    "original_text": deduped,
                                    "english_text": deduped_en,
                                    "full_final_english": self.finalized_english_text,
                                    "confidence": conf,
                                    "validation_status": "valid",
                                    "is_final": True,
                                    "processing_time_ms": 0.1,
                                    "model_name": model_manager.get_status().model_name,
                                }
                            )
                        return events

                await self.translation_queue.put(
                    TranslationJob(
                        segment_id=seg_id,
                        revision=1,
                        original_text=deduped,
                        detected_language=primary_lang,
                        confidence=conf,
                        samples=processed.samples,
                        start_time=start_s,
                        end_time=end_s,
                        is_final=True,
                    )
                )

        return events

    async def process_translation_job(self, job: TranslationJob) -> dict | None:
        """Stage 2: Translate a transcribed segment into target_language using IndicTrans2 / NLLB-200."""
        start_t = time.perf_counter()
        tgt = (self.target_language or "en").split("-")[0].lower()
        if tgt == "en":
            english_text, val_status = await speech_engine.translate_text_or_audio(
                original_text=job.original_text,
                detected_lang=job.detected_language,
                samples=job.samples,
                grammar_correction=self.grammar_correction,
                enable_fallback=self.enable_fallback,
            )
        else:
            fb = await asyncio.to_thread(
                fallback_translator.translate_text,
                job.original_text,
                job.detected_language,
                tgt,
            )
            english_text = (fb.translated_text or "").strip() if fb.available else ""
            if not english_text:
                english_text = "Unable to reliably translate this speech segment."
                val_status = "uncertain"
            else:
                val_status = "valid"
                if tgt == "en":
                    english_text = normalize_english_text(english_text, grammar_correction=self.grammar_correction)
            q_rep = validate_translation_quality(job.original_text, english_text, job.detected_language, tgt)
            if val_status == "valid" and not q_rep.is_acceptable:
                val_status = q_rep.status

        proc_ms = round((time.perf_counter() - start_t) * 1000.0, 2)

        if not english_text:
            return None

        if val_status == "uncertain" and job.is_final:
            self.uncertain_segments += 1

        if job.is_final:
            deduped_en = deduplicate_overlap(self.finalized_english_text, english_text)
            if not deduped_en:
                return None
            self.finalized_english_text = f"{self.finalized_english_text} {deduped_en}".strip()
            self.preliminary_english_text = ""
            out_text = deduped_en
        else:
            self.preliminary_english_text = english_text
            out_text = english_text

        self.sequence += 1
        return {
            "type": "translation_final" if job.is_final else "translation_partial",
            "protocol_version": self.protocol_version,
            "session_id": self.session_id,
            "segment_id": job.segment_id,
            "sequence": self.sequence,
            "revision": job.revision,
            "detected_language": job.detected_language,
            "detected_languages": list(self.detected_languages),
            "output_language": self.target_language,
            "start_time": job.start_time,
            "end_time": job.end_time,
            "original_text": job.original_text,
            "english_text": out_text,
            "full_final_english": self.finalized_english_text,
            "confidence": job.confidence,
            "validation_status": val_status,
            "is_final": job.is_final,
            "processing_time_ms": proc_ms,
            "model_name": model_manager.get_status().model_name,
        }

    def _next_final_seg_id(self) -> str:
        self.segment_counter += 1
        return f"{self.session_id}-seg-{self.segment_counter}"

    def _merge_languages(self, codes: list[str]) -> None:
        for code in codes:
            if code not in ("unknown", "uncertain") and code not in self.detected_languages:
                self.detected_languages.append(code)

    def _build_transcription_event(
        self,
        seg_id: str,
        revision: int,
        original_text: str,
        detected_lang: str,
        confidence: float | None,
        is_final: bool,
        start_s: float,
        end_s: float,
        proc_ms: float,
    ) -> dict:
        self.sequence += 1
        return {
            "type": "transcription_final" if is_final else "transcription_partial",
            "protocol_version": self.protocol_version,
            "session_id": self.session_id,
            "segment_id": seg_id,
            "sequence": self.sequence,
            "revision": revision,
            "detected_language": detected_lang,
            "detected_languages": list(self.detected_languages),
            "start_time": start_s,
            "end_time": end_s,
            "original_text": original_text,
            "full_final_original": self.finalized_original_text,
            "confidence": confidence,
            "is_final": is_final,
            "processing_time_ms": proc_ms,
            "model_name": model_manager.get_status().model_name,
            "queued_seconds": self.queued_seconds,
        }
