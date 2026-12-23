from __future__ import annotations

import asyncio
import gc
import threading
import time
from pathlib import Path

import numpy as np

from app.core.config import settings
from app.core.logging import logger
from app.engines.base_engine import BaseSTTEngine, EngineSegment, EngineTranscriptionResult

WHISPER_CPP_CATALOG: dict[str, dict] = {
    "tiny-q5_1": {
        "filename": "ggml-tiny-q5_1.bin",
        "subdir": "whisper-tiny-q5",
        "approx_size_mb": 32.2,
        "quantization": "Q5_1",
        "params_m": 39,
    },
    "base-q5_1": {
        "filename": "ggml-base-q5_1.bin",
        "subdir": "whisper-base-q5",
        "approx_size_mb": 59.7,
        "quantization": "Q5_1",
        "params_m": 74,
    },
    "small-q5_1": {
        "filename": "ggml-small-q5_1.bin",
        "subdir": "whisper-small-q5",
        "approx_size_mb": 190.0,
        "quantization": "Q5_1",
        "params_m": 244,
    },
    "medium-q5_0": {
        "filename": "ggml-medium-q5_0.bin",
        "subdir": "whisper-medium-q5",
        "approx_size_mb": 539.0,
        "quantization": "Q5_0",
        "params_m": 769,
    },
}


class WhisperCppEngine(BaseSTTEngine):
    """Persistent, thread-safe whisper.cpp engine via pywhispercpp (GGML Q5_1/Q5_0/Q4/Q8)."""

    def __init__(self) -> None:
        self._model = None
        self._model_key: str | None = None
        self._model_path: Path | None = None
        self._n_threads: int = settings.CPU_THREADS
        self._load_time_ms: float | None = None
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()

    def is_available(self) -> bool:
        try:
            import pywhispercpp.model  # noqa: F401
            return True
        except ImportError:
            return False

    @staticmethod
    def resolve_ggml_path(model_key: str) -> Path | None:
        """Locate a GGML model file in the model cache directory without touching Faster-Whisper."""
        meta = WHISPER_CPP_CATALOG.get(model_key)
        cache_dir = settings.model_cache_path
        if meta:
            candidate = cache_dir / meta["subdir"] / meta["filename"]
            if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 1024 * 1024:
                return candidate
        # Allow direct path or filename lookup inside cache_dir
        direct = Path(model_key)
        if direct.exists() and direct.is_file() and direct.suffix == ".bin":
            return direct
        for p in cache_dir.rglob("ggml-*.bin"):
            if model_key in p.name and ".en." not in p.name:
                return p
        return None

    def list_installed_models(self) -> list[str]:
        installed: list[str] = []
        for key in WHISPER_CPP_CATALOG:
            if self.resolve_ggml_path(key) is not None:
                installed.append(key)
        return installed

    def load(self, model_path_or_id: str, n_threads: int | None = None, **kwargs) -> float:
        if not self.is_available():
            raise RuntimeError("pywhispercpp is not installed. Install with: pip install pywhispercpp")

        resolved = self.resolve_ggml_path(model_path_or_id)
        if resolved is None:
            raise FileNotFoundError(
                f"GGML model '{model_path_or_id}' not found in {settings.model_cache_path}. "
                "Download it first or use a Faster-Whisper profile."
            )

        with self._lock:
            if self._model is not None and self._model_path == resolved:
                return self._load_time_ms or 0.0

            self._unload_locked()
            from pywhispercpp.model import Model

            threads = max(1, n_threads or settings.CPU_THREADS)
            t0 = time.perf_counter()
            self._model = Model(
                str(resolved),
                n_threads=threads,
                print_progress=False,
                print_realtime=False,
                print_timestamps=False,
                redirect_whispercpp_logs_to=None,
            )
            self._model_key = model_path_or_id
            self._model_path = resolved
            self._n_threads = threads
            self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.info(
                f"whisper.cpp loaded '{resolved.name}' ({resolved.stat().st_size / (1024*1024):.1f} MB) "
                f"with {threads} threads in {self._load_time_ms}ms"
            )
            return self._load_time_ms

    def _unload_locked(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._model_key = None
            self._model_path = None
            gc.collect()

    def unload(self) -> None:
        with self._lock:
            self._unload_locked()

    def cancel(self) -> None:
        self._cancel_event.set()

    def reset_cancel(self) -> None:
        self._cancel_event.clear()

    def transcribe(
        self,
        samples: np.ndarray,
        task: str = "transcribe",
        language: str | None = None,
        beam_size: int = 1,
        temperature: float = 0.0,
        **kwargs,
    ) -> EngineTranscriptionResult:
        if self._model is None:
            raise RuntimeError("WhisperCppEngine model is not loaded.")

        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=0, dtype=np.float32)
        duration_sec = float(audio.shape[0]) / float(settings.SAMPLE_RATE)

        translate_flag = task == "translate"
        lang_arg = "" if (not language or language == "auto") else language

        self._cancel_event.clear()
        with self._lock:
            t0 = time.perf_counter()
            raw_segments = self._model.transcribe(
                audio,
                n_threads=kwargs.get("n_threads", self._n_threads),
                translate=translate_flag,
                language=lang_arg,
                temperature=float(temperature),
                no_context=bool(kwargs.get("no_context", True)),
                single_segment=bool(kwargs.get("single_segment", False)),
                abort_callback=lambda: self._cancel_event.is_set(),
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        segments: list[EngineSegment] = []
        texts: list[str] = []
        for idx, seg in enumerate(raw_segments):
            txt = (getattr(seg, "text", "") or "").strip()
            if not txt:
                continue
            t0_s = float(getattr(seg, "t0", 0)) / 100.0
            t1_s = float(getattr(seg, "t1", 0)) / 100.0
            segments.append(
                EngineSegment(
                    segment_index=idx,
                    start_time=round(t0_s, 2),
                    end_time=round(max(t0_s, t1_s), 2),
                    text=txt,
                    detected_language=language if (language and language != "auto") else "auto",
                )
            )
            texts.append(txt)

        joined = " ".join(texts).strip()
        return EngineTranscriptionResult(
            text=joined,
            segments=segments,
            detected_language="en" if translate_flag else (lang_arg or "auto"),
            duration_seconds=round(duration_sec, 2),
            processing_time_ms=elapsed_ms,
            engine_name="whisper_cpp",
            model_name=self._model_key or "",
        )

    async def transcribe_async(self, samples: np.ndarray, **kwargs) -> EngineTranscriptionResult:
        return await asyncio.to_thread(self.transcribe, samples, **kwargs)


whisper_cpp_engine = WhisperCppEngine()
