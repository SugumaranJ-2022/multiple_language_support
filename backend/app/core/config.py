from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


SupportedWhisperModel = Literal["tiny", "base", "small", "medium", "large-v3"]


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
    MODEL_DEVICE: Literal["auto", "cpu", "cuda"] = "auto"
    CPU_COMPUTE_TYPE: str = "int8"
    GPU_COMPUTE_TYPE: str = "float16"
    CPU_THREADS: int = Field(default_factory=lambda: min(8, os.cpu_count() or 4), ge=1, le=64)
    MODEL_CACHE_DIR: str = "./models"
    MODEL_OFFLINE_MODE: bool = False

    AUTO_LANGUAGE_DETECTION: bool = True
    MULTILINGUAL_MODE: bool = True
    OUTPUT_LANGUAGE: Literal["en"] = "en"

    SAMPLE_RATE: int = Field(default=16000, ge=8000, le=48000)
    AUDIO_CHANNELS: int = Field(default=1, ge=1, le=2)
    VAD_ENABLED: bool = True
    VAD_THRESHOLD: float = Field(default=0.30, ge=0.1, le=0.9)
    SILENCE_ENDPOINT_MS: int = Field(default=500, ge=300, le=3000)
    SPEECH_PADDING_MS: int = Field(default=300, ge=100, le=1000)
    BEAM_SIZE: int = Field(default=1, ge=1, le=10)
    NLLB_BEAM_SIZE: int = Field(default=1, ge=1, le=8)

    STREAM_MIN_WINDOW_SECONDS: float = Field(default=1.5, ge=1.0, le=10.0)
    STREAM_WINDOW_SECONDS: float = Field(default=12.0, ge=3.0, le=30.0)
    STREAM_MAX_WINDOW_SECONDS: float = Field(default=25.0, ge=10.0, le=35.0)
    STREAM_OVERLAP_SECONDS: float = Field(default=2.5, ge=0.5, le=5.0)

    MAX_UPLOAD_SIZE_MB: int = Field(default=100, ge=1, le=1024)
    MAX_AUDIO_DURATION_SECONDS: int = Field(default=7200, ge=10, le=28800)
    MAX_CONCURRENT_INFERENCE: int = Field(default=1, ge=1, le=4)

    ENABLE_FALLBACK_TRANSLATION: bool = True
    ENABLE_GRAMMAR_CORRECTION: bool = False

    DATABASE_URL: str = "sqlite:///./data/linguavoice.db"
    SAVE_HISTORY: bool = False
    SAVE_AUDIO: bool = False

    ALLOWED_ORIGINS: str = "http://localhost:5173"

    @field_validator("OUTPUT_LANGUAGE")
    @classmethod
    def enforce_english_output(cls, value: str) -> str:
        if value != "en":
            raise ValueError("OUTPUT_LANGUAGE must remain 'en' (English).")
        return value

    @property
    def allowed_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]

    @property
    def model_cache_path(self) -> Path:
        path = Path(self.MODEL_CACHE_DIR)
        if not path.is_absolute() and self.MODEL_CACHE_DIR in ("./models", "models"):
            repo_models = Path(__file__).resolve().parents[3] / "models"
            if repo_models.exists():
                path = repo_models
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def max_upload_size_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024


settings = Settings()
