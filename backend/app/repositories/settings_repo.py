from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.config import settings as env_settings
from app.models.db_models import ApplicationSettings
from app.schemas.api_schemas import SettingsSchema


def _get_or_create_row(db: Session) -> ApplicationSettings:
    row = db.get(ApplicationSettings, 1)
    if row is None:
        row = ApplicationSettings(
            id=1,
            selected_model=env_settings.WHISPER_MODEL,
            model_preset="balanced",
            preferred_device=env_settings.MODEL_DEVICE,
            auto_language_detection=env_settings.AUTO_LANGUAGE_DETECTION,
            language_override="auto",
            mic_sensitivity=1.0,
            noise_suppression=True,
            echo_cancellation=True,
            grammar_correction=env_settings.ENABLE_GRAMMAR_CORRECTION,
            vad_enabled=env_settings.VAD_ENABLED,
            vad_threshold=env_settings.VAD_THRESHOLD,
            silence_duration_ms=env_settings.SILENCE_ENDPOINT_MS,
            enable_fallback_translation=env_settings.ENABLE_FALLBACK_TRANSLATION,
            stream_window_seconds=env_settings.STREAM_WINDOW_SECONDS,
            stream_overlap_seconds=env_settings.STREAM_OVERLAP_SECONDS,
            save_history=env_settings.SAVE_HISTORY,
            save_audio=env_settings.SAVE_AUDIO,
            theme="system",
        )
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def get_settings(db: Session) -> SettingsSchema:
    row = _get_or_create_row(db)
    return SettingsSchema(
        selected_model=row.selected_model,  # type: ignore[arg-type]
        model_preset=row.model_preset,  # type: ignore[arg-type]
        preferred_device=row.preferred_device,  # type: ignore[arg-type]
        auto_language_detection=row.auto_language_detection,
        language_override=row.language_override,  # type: ignore[arg-type]
        mic_sensitivity=row.mic_sensitivity,
        noise_suppression=row.noise_suppression,
        echo_cancellation=row.echo_cancellation,
        grammar_correction=row.grammar_correction,
        vad_enabled=row.vad_enabled,
        vad_threshold=row.vad_threshold,
        silence_duration_ms=row.silence_duration_ms,
        enable_fallback_translation=row.enable_fallback_translation,
        stream_window_seconds=row.stream_window_seconds,
        stream_overlap_seconds=row.stream_overlap_seconds,
        save_history=row.save_history,
        save_audio=row.save_audio,
        theme=row.theme,  # type: ignore[arg-type]
    )


def update_settings(db: Session, payload: SettingsSchema) -> SettingsSchema:
    row = _get_or_create_row(db)
    for field_name, value in payload.model_dump().items():
        setattr(row, field_name, value)
    db.commit()
    db.refresh(row)
    return get_settings(db)
