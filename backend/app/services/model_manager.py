from __future__ import annotations

import asyncio
import gc
import time
from dataclasses import dataclass, field
from typing import Literal

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel

from app.core.config import SupportedWhisperModel, settings
from app.core.logging import logger
from app.services.metrics import get_system_ram_mb

ModelState = Literal["unloaded", "loading", "ready", "error"]

MODEL_CATALOG = [
    {
        "id": "tiny",
        "name": "Whisper Tiny",
        "mode": "Ultra-Fast",
        "purpose": "Fastest offline CPU transcription for real-time speech",
        "approx_size_mb": 75,
        "recommended_ram_gb": 2,
    },
    {
        "id": "base",
        "name": "Whisper Base",
        "mode": "Lightweight",
        "purpose": "Low-resource devices and fast testing",
        "approx_size_mb": 145,
        "recommended_ram_gb": 4,
    },
    {
        "id": "small",
        "name": "Whisper Small",
        "mode": "Balanced",
        "purpose": "Default CPU/laptop model balancing speed and accuracy",
        "approx_size_mb": 485,
        "recommended_ram_gb": 8,
    },
    {
        "id": "medium",
        "name": "Whisper Medium",
        "mode": "Accurate",
        "purpose": "Improved multilingual translation quality",
        "approx_size_mb": 1530,
        "recommended_ram_gb": 16,
    },
    {
        "id": "large-v3",
        "name": "Whisper Large V3",
        "mode": "High accuracy",
        "purpose": "Highest translation accuracy (recommended on GPU or high-RAM systems)",
        "approx_size_mb": 3090,
        "recommended_ram_gb": 16,
    },
]


@dataclass
class ModelStatusInfo:
    model_name: str
    state: ModelState
    device: str
    compute_type: str
    cuda_available: bool
    cpu_threads: int
    offline_mode: bool
    load_time_ms: float | None = None
    error_message: str | None = None
    cached_models: list[str] = field(default_factory=list)


class ModelManager:
    """Manages Faster-Whisper model lifecycle, caching, device fallback, and concurrency."""

    def __init__(self) -> None:
        self._model: WhisperModel | None = None
        self._model_name: str = settings.WHISPER_MODEL
        self._state: ModelState = "unloaded"
        self._device: str = "cpu"
        self._compute_type: str = settings.CPU_COMPUTE_TYPE
        self._load_time_ms: float | None = None
        self._error_message: str | None = None
        self._lock = asyncio.Lock()
        self._inference_semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_INFERENCE)

    @staticmethod
    def is_cuda_available() -> bool:
        try:
            return ctranslate2.get_cuda_device_count() > 0
        except Exception:
            return False

    def _resolve_device_and_compute(self, preferred_device: str | None = None) -> tuple[str, str]:
        pref = (preferred_device or settings.MODEL_DEVICE).lower()
        if pref == "cuda" or (pref == "auto" and self.is_cuda_available()):
            if self.is_cuda_available():
                return "cuda", settings.GPU_COMPUTE_TYPE
            logger.warning("CUDA requested or preferred, but no CUDA device was detected. Falling back to CPU.")
        return "cpu", settings.CPU_COMPUTE_TYPE

    def list_cached_models(self) -> list[str]:
        cache_dir = settings.model_cache_path
        if not cache_dir.exists():
            return []
        found: list[str] = []
        for entry in cache_dir.iterdir():
            name_lower = entry.name.lower()
            for item in MODEL_CATALOG:
                if item["id"] in name_lower and item["id"] not in found:
                    found.append(item["id"])
        return found

    def get_status(self) -> ModelStatusInfo:
        return ModelStatusInfo(
            model_name=self._model_name,
            state=self._state,
            device=self._device,
            compute_type=self._compute_type,
            cuda_available=self.is_cuda_available(),
            cpu_threads=settings.CPU_THREADS,
            offline_mode=settings.MODEL_OFFLINE_MODE,
            load_time_ms=self._load_time_ms,
            error_message=self._error_message,
            cached_models=self.list_cached_models(),
        )

    def _load_sync(self, model_name: SupportedWhisperModel, preferred_device: str | None = None) -> None:
        self._unload_sync()
        self._state = "loading"
        self._model_name = model_name
        self._error_message = None

        device, compute_type = self._resolve_device_and_compute(preferred_device)
        start = time.perf_counter()
        try:
            self._model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
                cpu_threads=settings.CPU_THREADS,
                download_root=str(settings.model_cache_path),
                local_files_only=settings.MODEL_OFFLINE_MODE,
            )
            self._device = device
            self._compute_type = compute_type
        except Exception as exc:
            if device == "cuda":
                logger.warning(f"CUDA model initialization failed ({exc}); falling back to CPU INT8.")
                device = "cpu"
                compute_type = settings.CPU_COMPUTE_TYPE
                self._model = WhisperModel(
                    model_name,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=settings.CPU_THREADS,
                    download_root=str(settings.model_cache_path),
                    local_files_only=settings.MODEL_OFFLINE_MODE,
                )
                self._device = device
                self._compute_type = compute_type
            else:
                self._state = "error"
                self._error_message = (
                    "The model must be downloaded before offline use."
                    if settings.MODEL_OFFLINE_MODE
                    else f"Failed to load Whisper model '{model_name}': {exc}"
                )
                raise

        # Warm up with 0.5s of silence so first real inference is fast
        try:
            silence = np.zeros(int(settings.SAMPLE_RATE * 0.5), dtype=np.float32)
            segments, _ = self._model.transcribe(
                silence, task="translate", beam_size=1, temperature=0.0, vad_filter=False
            )
            list(segments)
        except Exception:
            pass

        self._load_time_ms = round((time.perf_counter() - start) * 1000.0, 2)
        self._state = "ready"
        logger.info(
            f"Model '{model_name}' ready on device={self._device} ({self._compute_type}) in {self._load_time_ms}ms"
        )

    def _unload_sync(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            gc.collect()
        self._state = "unloaded"

    async def ensure_loaded(
        self,
        model_name: SupportedWhisperModel | None = None,
        preferred_device: str | None = None,
    ) -> WhisperModel:
        async with self._lock:
            if model_name is None and self._model is not None and self._state == "ready":
                return self._model
            target_model: SupportedWhisperModel = model_name or self._model_name or settings.WHISPER_MODEL  # type: ignore[assignment]
            if self._model is not None and self._model_name == target_model and self._state == "ready":
                return self._model
            await asyncio.to_thread(self._load_sync, target_model, preferred_device)
            assert self._model is not None
            return self._model

    async def switch_model(
        self,
        model_name: SupportedWhisperModel,
        preferred_device: str | None = None,
    ) -> ModelStatusInfo:
        async with self._lock:
            await asyncio.to_thread(self._load_sync, model_name, preferred_device)
            return self.get_status()

    async def unload(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._unload_sync)

    def recommend_model(
        self,
        language: str | None = None,
        duration_seconds: float | None = None,
        profile: str = "auto",
    ) -> dict:
        """Select optimal Whisper model & beam size from hardware + benchmark evidence."""
        cuda_ok = self.is_cuda_available()
        _, avail_ram_mb = get_system_ram_mb()
        cached = self.list_cached_models()
        lang = (language or "auto").split("-")[0].lower()

        explicit_map: dict[str, tuple[SupportedWhisperModel, int, str]] = {
            "ultra_fast": ("tiny", 1, "Ultra-Fast profile selected (Whisper Tiny INT8)."),
            "fast": ("base", 1, "Fast profile selected (Whisper Base INT8)."),
            "balanced": ("small", 2, "Balanced profile selected (Whisper Small INT8)."),
            "accuracy": ("medium", 2, "Accuracy profile selected (Whisper Medium INT8)."),
        }
        if profile in explicit_map:
            rec_model, beam, reason = explicit_map[profile]
            return {
                "recommended_model": rec_model,
                "beam_size": beam,
                "reason": reason,
                "cuda_available": cuda_ok,
                "available_ram_mb": avail_ram_mb,
                "cached_models": cached,
            }

        # Smart Auto Mode based on hardware + 150-clip benchmark evidence
        if cuda_ok:
            rec_model = "medium" if ("medium" in cached or avail_ram_mb >= 4000) else "small"
            beam = 2
            reason = f"CUDA GPU detected; selected '{rec_model}' for high accuracy and real-time speed."
        elif lang == "en":
            if "base" in cached:
                rec_model = "base"
            elif "tiny" in cached:
                rec_model = "tiny"
            else:
                rec_model = "small"
            beam = 1
            reason = f"English on CPU: selected '{rec_model}' (fast RTF < 0.15, low WER in 150-clip benchmark)."
        else:
            # Indic or multilingual auto: Small is the CPU sweet spot; fall back to Base/Tiny if RAM is tight
            if avail_ram_mb > 0 and avail_ram_mb < 2000 and "base" in cached:
                rec_model = "base"
                beam = 1
                reason = "Low available RAM (<2 GB); selected 'base' to avoid memory pressure."
            elif "small" in cached or not cached:
                rec_model = "small"
                beam = 1 if lang == "auto" else 2
                reason = f"Multilingual/Indic on CPU: selected 'small' (best CPU speed/accuracy balance)."
            elif "base" in cached:
                rec_model = "base"
                beam = 1
                reason = "Fallback to cached 'base' model on CPU."
            else:
                rec_model = "tiny"
                beam = 1
                reason = "Fallback to cached 'tiny' model on CPU."

        if duration_seconds is not None and duration_seconds > 120 and not cuda_ok and rec_model == "medium":
            rec_model = "small"
            reason += " (Capped to 'small' for >2 min CPU upload)."

        return {
            "recommended_model": rec_model,
            "beam_size": beam,
            "reason": reason,
            "cuda_available": cuda_ok,
            "available_ram_mb": avail_ram_mb,
            "cached_models": cached,
        }

    @property
    def inference_semaphore(self) -> asyncio.Semaphore:
        return self._inference_semaphore


model_manager = ModelManager()
