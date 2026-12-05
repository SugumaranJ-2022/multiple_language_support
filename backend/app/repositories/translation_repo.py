from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.models.db_models import TranslationSegment, TranslationSession
from app.schemas.api_schemas import HistoryCreateRequest, HistorySessionResponse, HistoryUpdateRequest, SegmentSchema


def _to_response(row: TranslationSession, include_segments: bool = True) -> HistorySessionResponse:
    try:
        langs = json.loads(row.detected_languages)
        if not isinstance(langs, list):
            langs = []
    except Exception:
        langs = []

    segments = []
    if include_segments and row.segments:
        segments = [
            SegmentSchema(
                segment_index=s.segment_index,
                start_time=s.start_time,
                end_time=s.end_time,
                detected_language=s.detected_language,
                language_probability=s.language_probability,
                original_text=s.original_text,
                english_text=s.english_text,
                is_final=s.is_final,
                validation_status=s.validation_status,
            )
            for s in row.segments
        ]

    return HistorySessionResponse(
        id=row.id,
        title=row.title,
        source_type=row.source_type,
        detected_languages=langs,
        original_source_text=row.original_source_text,
        edited_source_text=row.edited_source_text,
        original_english_text=row.original_english_text,
        edited_english_text=row.edited_english_text,
        output_language=row.output_language,
        audio_duration_seconds=row.audio_duration_seconds,
        processing_time_ms=row.processing_time_ms,
        model_name=row.model_name,
        model_device=row.model_device,
        processing_status=row.processing_status,
        created_at=row.created_at,
        updated_at=row.updated_at,
        segments=segments,
    )


def create_session(db: Session, payload: HistoryCreateRequest) -> HistorySessionResponse:
    session_row = TranslationSession(
        title=payload.title,
        source_type=payload.source_type,
        detected_languages=json.dumps(payload.detected_languages),
        original_source_text=payload.original_source_text,
        edited_source_text=payload.edited_source_text,
        original_english_text=payload.original_english_text,
        edited_english_text=payload.edited_english_text,
        output_language="en",
        audio_duration_seconds=payload.audio_duration_seconds,
        processing_time_ms=payload.processing_time_ms,
        model_name=payload.model_name,
        model_device=payload.model_device,
        processing_status=payload.processing_status,
    )
    for seg in payload.segments:
        session_row.segments.append(
            TranslationSegment(
                segment_index=seg.segment_index,
                start_time=seg.start_time,
                end_time=seg.end_time,
                detected_language=seg.detected_language,
                language_probability=seg.language_probability,
                original_text=seg.original_text,
                english_text=seg.english_text,
                is_final=seg.is_final,
                validation_status=seg.validation_status,
            )
        )
    db.add(session_row)
    db.commit()
    db.refresh(session_row)
    return _to_response(session_row)


def list_sessions(
    db: Session,
    search: str | None = None,
    language: str | None = None,
    model: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[HistorySessionResponse], int]:
    stmt = select(TranslationSession).options(selectinload(TranslationSession.segments))
    count_stmt = select(func.count(TranslationSession.id))

    filters = []
    if search:
        pattern = f"%{search.strip()}%"
        filters.append(
            or_(
                TranslationSession.title.ilike(pattern),
                TranslationSession.original_source_text.ilike(pattern),
                TranslationSession.edited_source_text.ilike(pattern),
                TranslationSession.original_english_text.ilike(pattern),
                TranslationSession.edited_english_text.ilike(pattern),
            )
        )
    if language and language != "all":
        filters.append(TranslationSession.detected_languages.ilike(f'%"{language}"%'))
    if model and model != "all":
        filters.append(TranslationSession.model_name == model)
    if date_from:
        filters.append(TranslationSession.created_at >= date_from)
    if date_to:
        filters.append(TranslationSession.created_at <= date_to)

    if filters:
        stmt = stmt.where(*filters)
        count_stmt = count_stmt.where(*filters)

    total = db.scalar(count_stmt) or 0
    rows = db.scalars(
        stmt.order_by(TranslationSession.created_at.desc()).limit(limit).offset(offset)
    ).all()
    return [_to_response(r) for r in rows], int(total)


def get_session(db: Session, session_id: str) -> HistorySessionResponse | None:
    row = db.scalar(
        select(TranslationSession)
        .options(selectinload(TranslationSession.segments))
        .where(TranslationSession.id == session_id)
    )
    return _to_response(row) if row else None


def update_session(db: Session, session_id: str, payload: HistoryUpdateRequest) -> HistorySessionResponse | None:
    row = db.scalar(
        select(TranslationSession)
        .options(selectinload(TranslationSession.segments))
        .where(TranslationSession.id == session_id)
    )
    if not row:
        return None
    if payload.title is not None:
        row.title = payload.title
    if payload.edited_source_text is not None:
        row.edited_source_text = payload.edited_source_text
    if payload.edited_english_text is not None:
        row.edited_english_text = payload.edited_english_text
    db.commit()
    db.refresh(row)
    return _to_response(row)


def delete_session(db: Session, session_id: str) -> bool:
    row = db.get(TranslationSession, session_id)
    if not row:
        return False
    db.delete(row)
    db.commit()
    return True


def clear_all_sessions(db: Session) -> int:
    result = db.execute(delete(TranslationSession))
    db.commit()
    return int(result.rowcount or 0)
