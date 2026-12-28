from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


SupportedWhisperModel = Literal["tiny", "base", "small", "medium", "large-v3"]
SupportedSTTEngine = Literal["faster_whisper", "whisper_cpp", "auto"]
SupportedModelProfile = Literal["ultra_lite", "lite", "balanced", "high_accuracy", "auto"]
SupportedTranslationMode = Literal["auto", "single_model", "dual_pipeline"]
SupportedLoadingStrategy = Literal["lazy", "on_demand", "warm_cache", "memory_aware"]


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "LinguaVoice AI"
    APP_ENV: Literal["development", "production", "test"] = "development"
    BACKEND_HOST: str = "127.0.0.1"
    BACKEND_PORT: int = 8000

    WHISPER_MODEL: SupportedWhisperModel = "small"
    STT_ENGINE: SupportedSTTEngine = "faster_whisper"
    MODEL_PROFILE: SupportedModelProfile = "high_accuracy"
    MODEL_DEVICE: Literal["auto", "cpu", "cuda"] = "auto"
    CPU_COMPUTE_TYPE: str = "int8"
    GPU_COMPUTE_TYPE: str = "float16"
    CPU_THREADS: int = Field(default_factory=lambda: min(4, max(2, (os.cpu_count() or 4) // 2)), ge=1, le=64)
    NLLB_THREADS: int = Field(default=2, ge=1, le=16)
    MODEL_CACHE_DIR: str = "./models"
    MODEL_OFFLINE_MODE: bool = False
    TRANSLATION_MODE: SupportedTranslationMode = "auto"
    MODEL_LOADING_STRATEGY: SupportedLoadingStrategy = "memory_aware"
    LOW_MEMORY_THRESHOLD_MB: int = Field(default=1500, ge=256, le=32768)
    ENABLE_MODEL_WARMUP: bool = True
    ENABLE_FAST_PREVIEW: bool = True
    ENABLE_AUTO_MODEL_ROUTING: bool = False
    ENABLE_CONTEXTUAL_VOCABULARY: bool = False
    CONTEXTUAL_VOCABULARY: str = (
        "SRM Institute of Science and Technology, SRM College, MCA, Computer Applications, "
        "Artificial Intelligence, Machine Learning, Generative AI, Python, JavaScript, React, "
        "FastAPI, Software Engineering"
    )
    PREVIEW_MODEL_DIR: str = "whisper-tiny-int8"
    ENABLE_BENCHMARK: bool = False

    AUTO_LANGUAGE_DETECTION: bool = True
    MULTILINGUAL_MODE: bool = True
    OUTPUT_LANGUAGE: Literal["en"] = "en"

    SAMPLE_RATE: int = Field(default=16000, ge=8000, le=48000)
    AUDIO_CHANNELS: int = Field(default=1, ge=1, le=2)
    VAD_ENABLED: bool = True
    VAD_THRESHOLD: float = Field(default=0.30, ge=0.1, le=0.9)
    SILENCE_ENDPOINT_MS: int = Field(default=750, ge=300, le=3000)
    SPEECH_PADDING_MS: int = Field(default=250, ge=100, le=1000)
    BEAM_SIZE: int = Field(default=1, ge=1, le=10)
    NLLB_BEAM_SIZE: int = Field(default=1, ge=1, le=8)

    STREAM_MIN_WINDOW_SECONDS: float = Field(default=3.0, ge=1.0, le=10.0)
    STREAM_WINDOW_SECONDS: float = Field(default=10.0, ge=3.0, le=30.0)
    STREAM_MAX_WINDOW_SECONDS: float = Field(default=12.0, ge=4.0, le=35.0)
    STREAM_OVERLAP_SECONDS: float = Field(default=0.5, ge=0.2, le=5.0)

    MAX_UPLOAD_SIZE_MB: int = Field(default=100, ge=1, le=1024)
    MAX_AUDIO_DURATION_SECONDS: int = Field(default=7200, ge=10, le=28800)
    MAX_CONCURRENT_INFERENCE: int = Field(default=1, ge=1, le=4)

    ENABLE_FALLBACK_TRANSLATION: bool = True
    ENABLE_GRAMMAR_CORRECTION: bool = False

    DATABASE_URL: str = "sqlite:///./data/linguavoice.db"
    SAVE_HISTORY: bool = False
    SAVE_AUDIO: bool = False

    ALLOWED_ORIGINS: str = "http://localhost:5173"

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def resolve_data_dir_db(cls, value: str) -> str:
        data_dir = os.environ.get("LINGUAVOICE_DATA_DIR")
        if data_dir and (not value or value == "sqlite:///./data/linguavoice.db"):
            db_path = Path(data_dir) / "linguavoice.db"
            db_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{db_path.as_posix()}"
        return value

    @field_validator("OUTPUT_LANGUAGE")
    @classmethod
    def enforce_english_output(cls, value: str) -> str:
        if value != "en":
            raise ValueError("OUTPUT_LANGUAGE must remain 'en' (English).")
        return value

    @property
    def allowed_origins_list(self) -> list[str]:
        origins = [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]
        local_origins = [
            f"http://127.0.0.1:{self.BACKEND_PORT}",
            f"http://localhost:{self.BACKEND_PORT}",
        ]
        for o in local_origins:
            if o not in origins:
                origins.append(o)
        return origins

    @property
    def model_cache_path(self) -> Path:
        path = Path(self.MODEL_CACHE_DIR)
        if not path.is_absolute() and self.MODEL_CACHE_DIR in ("./models", "models"):
            base_env = os.environ.get("LINGUAVOICE_BASE_DIR")
            if base_env and (Path(base_env) / "models").exists():
                path = Path(base_env) / "models"
            else:
                repo_models = Path(__file__).resolve().parents[3] / "models"
                if repo_models.exists():
                    path = repo_models
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def max_upload_size_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024


settings = Settings()
