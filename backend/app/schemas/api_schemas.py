from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.core.config import SupportedModelProfile, SupportedWhisperModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    output_language: Literal["en"] = "en"


class ModelStatusResponse(BaseModel):
    model_name: str
    state: Literal["unloaded", "loading", "ready", "error"]
    device: str
    compute_type: str
    cuda_available: bool
    cpu_threads: int
    offline_mode: bool
    load_time_ms: float | None = None
    error_message: str | None = None
    cached_models: list[str] = []
    engine: str = "faster_whisper"
    profile: str = "high_accuracy"
    active_model_size_mb: float | None = None


class ModelLoadRequest(BaseModel):
    model_name: SupportedWhisperModel
    preferred_device: Literal["auto", "cpu", "cuda"] | None = None


class ProfileLoadRequest(BaseModel):
    profile: SupportedModelProfile
    preferred_device: Literal["auto", "cpu", "cuda"] | None = None


class SegmentSchema(BaseModel):
    segment_index: int
    start_time: float
    end_time: float
    detected_language: str
    language_probability: float | None = None
    original_text: str = ""
    english_text: str
    is_final: bool = True
    validation_status: str = "valid"
    user_notice: str | None = None


class LanguageMetadataSchema(BaseModel):
    primary_language: str
    primary_language_name: str
    detected_languages: list[str]
    is_mixed_language: bool
    confidence: float | None = None
    low_confidence: bool


class TranslationResponse(BaseModel):
    session_id: str | None = None
    english_text: str
    output_language: Literal["en"] = "en"
    segments: list[SegmentSchema]
    language_metadata: LanguageMetadataSchema
    audio_duration_seconds: float
    processing_time_ms: float
    model_name: str
    model_device: str
    word_count: int
    character_count: int
    status: str
    saved_to_history: bool = False


SupportedConversationLang = Literal["en", "ta", "te", "ml", "kn", "hi"]


class TextTranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    source_language: str = Field(default="auto", max_length=16)
    target_language: SupportedConversationLang = "en"
    is_final: bool = True
    grammar_correction: bool = False
    request_seq: int | None = None
    session_id: str | None = Field(default=None, max_length=128)
    utterance_id: str | None = Field(default=None, max_length=128)
    speaker: Literal["A", "B", "auto"] = "auto"


class TextTranslationResponse(BaseModel):
    original_text: str
    english_text: str
    translated_text: str
    detected_language: str
    target_language: SupportedConversationLang = "en"
    validation_status: str
    confidence_label: Literal["high", "medium", "low"] = "high"
    quality_issues: list[str] = []
    is_final: bool
    processing_time_ms: float
    translator_engine: str
    request_seq: int | None = None
    utterance_id: str | None = None
    speaker: str = "auto"


class HistoryCreateRequest(BaseModel):
    title: str = Field(default="Voice Translation Session", min_length=1, max_length=255)
    source_type: Literal["microphone", "upload"] = "microphone"
    detected_languages: list[str] = []
    original_source_text: str = ""
    edited_source_text: str | None = None
    original_english_text: str = ""
    edited_english_text: str | None = None
    audio_duration_seconds: float = Field(default=0.0, ge=0.0)
    processing_time_ms: float = Field(default=0.0, ge=0.0)
    model_name: str = "small"
    model_device: str = "cpu"
    processing_status: str = "completed"
    segments: list[SegmentSchema] = []


class HistoryUpdateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=255)
    edited_source_text: str | None = None
    edited_english_text: str | None = None


class HistorySessionResponse(BaseModel):
    id: str
    title: str
    source_type: str
    detected_languages: list[str]
    original_source_text: str = ""
    edited_source_text: str | None = None
    original_english_text: str
    edited_english_text: str | None = None
    output_language: str
    audio_duration_seconds: float
    processing_time_ms: float
    model_name: str
    model_device: str
    processing_status: str
    created_at: datetime
    updated_at: datetime
    segments: list[SegmentSchema] = []


class HistoryListResponse(BaseModel):
    items: list[HistorySessionResponse]
    total: int
    limit: int
    offset: int


class SettingsSchema(BaseModel):
    selected_model: SupportedWhisperModel = "small"
    model_preset: Literal["fast", "balanced", "high_accuracy", "maximum_accuracy"] = "balanced"
    preferred_device: Literal["auto", "cpu", "cuda"] = "auto"
    auto_language_detection: bool = True
    language_override: Literal["auto", "en", "ta", "te", "ml", "hi"] = "auto"
    mic_sensitivity: float = Field(default=1.0, ge=0.2, le=3.0)
    noise_suppression: bool = True
    echo_cancellation: bool = True
    grammar_correction: bool = False
    vad_enabled: bool = True
    vad_threshold: float = Field(default=0.45, ge=0.1, le=0.9)
    silence_duration_ms: int = Field(default=900, ge=300, le=3000)
    enable_fallback_translation: bool = True
    stream_window_seconds: float = Field(default=12.0, ge=3.0, le=30.0)
    stream_overlap_seconds: float = Field(default=2.0, ge=0.5, le=5.0)
    save_history: bool = False
    save_audio: bool = False
    theme: Literal["light", "dark", "system"] = "system"
