from __future__ import annotations

import asyncio
import gc
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, Literal

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel

from app.core.config import SupportedModelProfile, SupportedSTTEngine, SupportedWhisperModel, settings
from app.core.logging import logger
from app.engines.whisper_cpp_engine import WHISPER_CPP_CATALOG, whisper_cpp_engine
from app.optimization.hardware_detector import detect_hardware
from app.optimization.model_inspector import inspect_installed_models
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

PERFORMANCE_PROFILES: dict[str, dict] = {
    "ultra_lite": {
        "id": "ultra_lite",
        "name": "Ultra Lite Mode",
        "engine": "whisper_cpp",
        "model": "tiny-q5_1",
        "approx_size_mb": 32.2,
        "translation_mode": "single_model",
        "priority": "Minimum storage and memory",
        "accuracy_note": "Experimental",
    },
    "lite": {
        "id": "lite",
        "name": "Lite Mode",
        "engine": "whisper_cpp",
        "model": "base-q5_1",
        "approx_size_mb": 59.7,
        "translation_mode": "single_model",
        "priority": "Lightweight deployment",
        "accuracy_note": "Good for English; experimental for Indic",
    },
    "balanced": {
        "id": "balanced",
        "name": "Balanced Mode",
        "engine": "whisper_cpp",
        "model": "small-q5_1",
        "approx_size_mb": 190.0,
        "translation_mode": "single_model",
        "priority": "Accuracy and performance balance",
        "accuracy_note": "Below 200 MB target",
    },
    "high_accuracy": {
        "id": "high_accuracy",
        "name": "High Accuracy Mode",
        "engine": "faster_whisper",
        "model": "small",
        "approx_size_mb": 240.0,
        "translation_mode": "auto",
        "priority": "Recognition and translation correctness",
        "accuracy_note": "Production default (permanent INT8 when converted)",
    },
}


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
    engine: str = "faster_whisper"
    profile: str = "high_accuracy"
    active_model_size_mb: float | None = None


class ModelManager:
    """Manages Faster-Whisper & whisper.cpp lifecycle, permanent INT8 caching, device fallback, and concurrency."""

    def __init__(self) -> None:
        self._model: WhisperModel | None = None
        self._preview_model: WhisperModel | None = None
        self._routed_models: dict[str, WhisperModel] = {}
        self._routed_load_times_ms: dict[str, float] = {}
        self._active_refs: dict[str, int] = {}
        self._last_used_at: dict[str, float] = {}
        self._thread_lock = threading.RLock()
        self._model_name: str = settings.WHISPER_MODEL
        self._engine: SupportedSTTEngine = settings.STT_ENGINE
        self._profile: SupportedModelProfile = settings.MODEL_PROFILE
        self._state: ModelState = "unloaded"
        self._device: str = "cpu"
        self._compute_type: str = settings.CPU_COMPUTE_TYPE
        self._load_time_ms: float | None = None
        self._active_model_size_mb: float | None = None
        self._error_message: str | None = None
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._inference_semaphore: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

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
        for cpp_key in whisper_cpp_engine.list_installed_models():
            if cpp_key not in found:
                found.append(cpp_key)
        return found

    def _resolve_ct2_model_arg(self, model_name: str, compute_type: str) -> tuple[str, float | None]:
        """Prefer permanent INT8 CTranslate2 directory on disk when available."""
        cache_dir = settings.model_cache_path
        if compute_type.startswith("int8"):
            int8_dir = cache_dir / f"whisper-{model_name}-int8"
            if (int8_dir / "model.bin").exists():
                size_mb = round(
                    sum(p.stat().st_size for p in int8_dir.rglob("*") if p.is_file()) / (1024.0 * 1024.0),
                    2,
                )
                return str(int8_dir), size_mb
        hf_dir = cache_dir / f"models--Systran--faster-whisper-{model_name}"
        if hf_dir.exists():
            size_mb = round(
                sum(p.stat().st_size for p in hf_dir.rglob("*") if p.is_file()) / (1024.0 * 1024.0),
                2,
            )
            return model_name, size_mb
        return model_name, None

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
            engine=self._engine,
            profile=self._profile,
            active_model_size_mb=self._active_model_size_mb,
        )

    @property
    def active_engine(self) -> str:
        return self._engine

    @property
    def active_profile(self) -> str:
        return self._profile

    def get_storage_summary(self) -> dict:
        info = inspect_installed_models()
        info["active_engine"] = self._engine
        info["active_profile"] = self._profile
        info["active_model"] = self._model_name
        info["active_model_size_mb"] = self._active_model_size_mb
        return info

    def get_hardware_summary(self) -> dict:
        return detect_hardware().to_dict()

    def _load_sync(self, model_name: SupportedWhisperModel, preferred_device: str | None = None) -> None:
        self._unload_sync()
        self._state = "loading"
        self._model_name = model_name
        self._engine = "faster_whisper"
        self._error_message = None

        device, compute_type = self._resolve_device_and_compute(preferred_device)
        model_arg, size_mb = self._resolve_ct2_model_arg(model_name, compute_type)
        start = time.perf_counter()
        try:
            self._model = WhisperModel(
                model_arg,
                device=device,
                compute_type=compute_type,
                cpu_threads=settings.CPU_THREADS,
                download_root=str(settings.model_cache_path),
                local_files_only=settings.MODEL_OFFLINE_MODE,
            )
            self._device = device
            self._compute_type = compute_type
            self._active_model_size_mb = size_mb
        except Exception as exc:
            if device == "cuda":
                logger.warning(f"CUDA model initialization failed ({exc}); falling back to CPU INT8.")
                device = "cpu"
                compute_type = settings.CPU_COMPUTE_TYPE
                model_arg, size_mb = self._resolve_ct2_model_arg(model_name, compute_type)
                self._model = WhisperModel(
                    model_arg,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=settings.CPU_THREADS,
                    download_root=str(settings.model_cache_path),
                    local_files_only=settings.MODEL_OFFLINE_MODE,
                )
                self._device = device
                self._compute_type = compute_type
                self._active_model_size_mb = size_mb
            else:
                self._state = "error"
                self._error_message = (
                    "The model must be downloaded before offline use."
                    if settings.MODEL_OFFLINE_MODE
                    else f"Failed to load Whisper model '{model_name}': {exc}"
                )
                raise

        if settings.ENABLE_MODEL_WARMUP:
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
            f"Model '{model_name}' ready on engine=faster_whisper device={self._device} ({self._compute_type}) "
            f"in {self._load_time_ms}ms (weights={self._active_model_size_mb} MB)"
        )

    def _load_whisper_cpp_sync(self, ggml_key: str) -> None:
        self._unload_sync()
        self._state = "loading"
        self._engine = "whisper_cpp"
        self._model_name = ggml_key
        self._error_message = None
        try:
            load_ms = whisper_cpp_engine.load(ggml_key, n_threads=settings.CPU_THREADS)
            resolved = whisper_cpp_engine.resolve_ggml_path(ggml_key)
            self._active_model_size_mb = (
                round(resolved.stat().st_size / (1024.0 * 1024.0), 2) if resolved else None
            )
            self._device = "cpu"
            self._compute_type = WHISPER_CPP_CATALOG.get(ggml_key, {}).get("quantization", "Q5_1")
            self._load_time_ms = load_ms
            self._state = "ready"
        except Exception as exc:
            self._state = "error"
            self._error_message = str(exc)
            raise

    def _unload_sync(self) -> None:
        with self._thread_lock:
            if self._model is not None:
                del self._model
                self._model = None
            if self._preview_model is not None:
                del self._preview_model
                self._preview_model = None
            if self._routed_models:
                self._routed_models.clear()
            self._active_refs.clear()
            self._last_used_at.clear()
            gc.collect()
            whisper_cpp_engine.unload()
            self._state = "unloaded"

    def acquire_model(self, model_key: str) -> None:
        """Increment active reference count so a model cannot be unloaded mid-inference."""
        with self._thread_lock:
            self._active_refs[model_key] = self._active_refs.get(model_key, 0) + 1
            self._last_used_at[model_key] = time.time()

    def release_model(self, model_key: str) -> None:
        """Decrement active reference count after inference completes."""
        with self._thread_lock:
            current = self._active_refs.get(model_key, 0)
            self._active_refs[model_key] = max(0, current - 1)
            self._last_used_at[model_key] = time.time()

    @contextmanager
    def use_model(self, model_key: str) -> Iterator[None]:
        """Thread-safe guard preventing model eviction while an active request uses it."""
        self.acquire_model(model_key)
        try:
            yield
        finally:
            self.release_model(model_key)

    def unload_model(self, model_key: str) -> bool:
        """Unload a specific cached model if no active request holds a reference."""
        with self._thread_lock:
            if self._active_refs.get(model_key, 0) > 0:
                logger.warning(f"Skip unloading '{model_key}': active inference in progress.")
                return False
            removed = False
            if model_key in self._routed_models:
                del self._routed_models[model_key]
                removed = True
            if self._model is not None and self._model_name == model_key:
                del self._model
                self._model = None
                self._state = "unloaded"
                removed = True
            if model_key == "preview" and self._preview_model is not None:
                del self._preview_model
                self._preview_model = None
                removed = True
            if removed:
                gc.collect()
                logger.info(f"Unloaded unused model '{model_key}' to free memory.")
            return removed

    def evict_unused_models(self, keep: set[str] | None = None, force: bool = False) -> list[str]:
        """Evict least-recently-used unreferenced models when memory is constrained or on_demand."""
        keep_set = keep or set()
        strategy = settings.MODEL_LOADING_STRATEGY
        _, avail_ram_mb = get_system_ram_mb()
        low_ram = avail_ram_mb > 0 and avail_ram_mb < settings.LOW_MEMORY_THRESHOLD_MB
        if not force and strategy != "on_demand" and not (strategy == "memory_aware" and low_ram):
            return []

        evicted: list[str] = []
        with self._thread_lock:
            candidates = sorted(
                (k for k in list(self._routed_models.keys()) if k not in keep_set),
                key=lambda k: self._last_used_at.get(k, 0.0),
            )
            for key in candidates:
                if self.unload_model(key):
                    evicted.append(key)
        return evicted

    def get_whisper_model_sync(self, target: Literal["tiny", "base", "small"]) -> tuple[WhisperModel, float]:
        """Thread-safe lazy loader for Whisper Tiny/Base/Small INT8 with RAM-aware eviction."""
        with self._thread_lock:
            if self._model is not None and self._model_name == target and self._state == "ready":
                self._last_used_at[target] = time.time()
                return self._model, self._load_time_ms or 0.0
            if target in self._routed_models:
                self._last_used_at[target] = time.time()
                return self._routed_models[target], self._routed_load_times_ms.get(target, 0.0)

        self.evict_unused_models(keep={target})

        t0 = time.perf_counter()
        device, compute_type = self._resolve_device_and_compute("cpu")
        model_arg, _ = self._resolve_ct2_model_arg(target, compute_type)
        loaded = WhisperModel(
            model_arg,
            device=device,
            compute_type=compute_type,
            cpu_threads=settings.CPU_THREADS,
            download_root=str(settings.model_cache_path),
            local_files_only=settings.MODEL_OFFLINE_MODE,
        )
        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with self._thread_lock:
            if target not in self._routed_models:
                self._routed_models[target] = loaded
                self._routed_load_times_ms[target] = load_ms
            self._last_used_at[target] = time.time()
            logger.info(f"Lifecycle manager loaded Whisper '{target}' ({compute_type}) in {load_ms}ms.")
            return self._routed_models[target], self._routed_load_times_ms[target]

    def get_routed_model_sync(self, detected_lang: str | None) -> tuple[WhisperModel, str]:
        """Auto Mode routing without unloading/reloading per sentence: en -> base-int8, Indic/unknown -> small-int8."""
        target: Literal["base", "small"] = "base" if detected_lang == "en" else "small"
        model, _ = self.get_whisper_model_sync(target)
        return model, target

    def get_all_model_statuses(self) -> dict:
        """Return explicit readiness, active reference counts, and resource state for Base, Small, and NLLB."""
        from app.services.fallback_translator import fallback_translator

        _, avail_ram_mb = get_system_ram_mb()
        with self._thread_lock:
            tiny_loaded = (
                (self._model is not None and self._model_name == "tiny" and self._state == "ready")
                or ("tiny" in self._routed_models)
            )
            base_loaded = (
                (self._model is not None and self._model_name == "base" and self._state == "ready")
                or ("base" in self._routed_models)
            )
            small_loaded = (
                (self._model is not None and self._model_name == "small" and self._state == "ready")
                or ("small" in self._routed_models)
            )
            nllb_loaded = fallback_translator.is_loaded()
            loaded_models = [
                name
                for name, flag in (
                    ("tiny", tiny_loaded),
                    ("base", base_loaded),
                    ("small", small_loaded),
                    ("nllb-200-int8", nllb_loaded),
                )
                if flag
            ]
            active_models = [k for k, v in self._active_refs.items() if v > 0]
            return {
                "loading_strategy": settings.MODEL_LOADING_STRATEGY,
                "low_memory_threshold_mb": settings.LOW_MEMORY_THRESHOLD_MB,
                "available_ram_mb": avail_ram_mb,
                "loaded_models": loaded_models,
                "active_models": active_models,
                "active_refs": dict(self._active_refs),
                "models": {
                    "whisper_tiny_int8": {
                        "model_id": "tiny",
                        "quantization": "int8",
                        "approx_size_mb": 42.26,
                        "loaded": tiny_loaded,
                        "active_requests": self._active_refs.get("tiny", 0),
                        "load_time_ms": self._routed_load_times_ms.get("tiny"),
                    },
                    "whisper_base_int8": {
                        "model_id": "base",
                        "quantization": "int8",
                        "approx_size_mb": 76.47,
                        "loaded": base_loaded,
                        "active_requests": self._active_refs.get("base", 0),
                        "load_time_ms": self._routed_load_times_ms.get("base"),
                    },
                    "whisper_small_int8": {
                        "model_id": "small",
                        "quantization": "int8",
                        "approx_size_mb": 240.32,
                        "loaded": small_loaded,
                        "active_requests": self._active_refs.get("small", 0),
                        "load_time_ms": self._routed_load_times_ms.get("small")
                        or (self._load_time_ms if self._model_name == "small" else None),
                    },
                    "nllb_200_int8": {
                        "model_id": "facebook/nllb-200-distilled-600M",
                        "quantization": "int8",
                        "approx_size_mb": 599.65,
                        "available": fallback_translator.is_available(),
                        "loaded": nllb_loaded,
                        "active_requests": self._active_refs.get("nllb-200-int8", 0),
                    },
                },
            }

    def get_preview_model_sync(self) -> WhisperModel | None:
        """Lazily load lightweight Stage-1 preview model (whisper-tiny-int8) when available."""
        if not settings.ENABLE_FAST_PREVIEW or self._engine != "faster_whisper":
            return None
        if self._preview_model is not None:
            return self._preview_model
        preview_dir = settings.model_cache_path / settings.PREVIEW_MODEL_DIR
        if not (preview_dir / "model.bin").exists():
            return None
        try:
            self._preview_model = WhisperModel(
                str(preview_dir),
                device="cpu",
                compute_type="int8",
                cpu_threads=min(2, settings.CPU_THREADS),
                local_files_only=True,
            )
            logger.info(f"Stage-1 fast preview model ready ({settings.PREVIEW_MODEL_DIR}).")
        except Exception as exc:
            logger.warning(f"Stage-1 preview model skipped ({exc}).")
            self._preview_model = None
        return self._preview_model

    async def ensure_loaded(
        self,
        model_name: SupportedWhisperModel | None = None,
        preferred_device: str | None = None,
    ) -> WhisperModel | None:
        async with self._get_lock():
            if self._engine == "whisper_cpp" and model_name is None:
                if self._state == "ready" and whisper_cpp_engine._model is not None:
                    return None
                prof = PERFORMANCE_PROFILES.get(self._profile, PERFORMANCE_PROFILES["balanced"])
                await asyncio.to_thread(self._load_whisper_cpp_sync, prof["model"])
                return None

            if model_name is None and self._model is not None and self._state == "ready":
                return self._model
            target_model: SupportedWhisperModel = model_name or self._model_name or settings.WHISPER_MODEL  # type: ignore[assignment]
            if target_model in WHISPER_CPP_CATALOG:
                target_model = settings.WHISPER_MODEL
            if self._model is not None and self._model_name == target_model and self._state == "ready":
                return self._model
            await asyncio.to_thread(self._load_sync, target_model, preferred_device)
            assert self._model is not None
            return self._model

    async def switch_profile(
        self,
        profile: SupportedModelProfile,
        preferred_device: str | None = None,
    ) -> ModelStatusInfo:
        if profile == "auto":
            hw = detect_hardware()
            if hw.cuda_available:
                profile = "high_accuracy"
            elif hw.available_ram_mb > 0 and hw.available_ram_mb < 1500:
                profile = "lite"
            else:
                profile = "high_accuracy"

        spec = PERFORMANCE_PROFILES[profile]
        async with self._get_lock():
            self._profile = profile
            if spec["engine"] == "whisper_cpp":
                await asyncio.to_thread(self._load_whisper_cpp_sync, spec["model"])
            else:
                await asyncio.to_thread(self._load_sync, spec["model"], preferred_device)
            return self.get_status()

    async def switch_model(
        self,
        model_name: SupportedWhisperModel,
        preferred_device: str | None = None,
    ) -> ModelStatusInfo:
        async with self._get_lock():
            await asyncio.to_thread(self._load_sync, model_name, preferred_device)
            return self.get_status()

    async def unload(self) -> None:
        async with self._get_lock():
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
        loop = asyncio.get_running_loop()
        if self._inference_semaphore is None or self._sem_loop is not loop:
            self._inference_semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_INFERENCE)
            self._sem_loop = loop
        return self._inference_semaphore


model_manager = ModelManager()
