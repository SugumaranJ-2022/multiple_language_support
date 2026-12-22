from __future__ import annotations

import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import (
    cleanup_temp_files,
    create_safe_temp_file,
    sanitize_filename,
    validate_audio_extension,
    validate_content_type,
)
from app.database.session import get_db
from app.repositories import settings_repo, translation_repo
from app.schemas.api_schemas import (
    HistoryCreateRequest,
    LanguageMetadataSchema,
    SegmentSchema,
    TextTranslationRequest,
    TextTranslationResponse,
    TranslationResponse,
)
from app.services.audio_processor import AudioProcessingError, decode_audio_file
from app.services.conversation_memory import ConversationTurn, conversation_memory
from app.services.fallback_translator import fallback_translator, infer_lang_code_from_script
from app.services.model_manager import model_manager
from app.services.quality_validator import validate_translation_quality
from app.services.speech_engine import speech_engine
from app.services.text_processor import normalize_english_text

router = APIRouter(prefix="/api", tags=["translation"])


async def _handle_audio_translation(
    file: UploadFile,
    source_type: str,
    language_override: str | None,
    save_to_history: bool | None,
    title: str | None,
    db: Session,
    performance_profile: str | None = None,
    target_language: str = "en",
    auto_detect: bool = False,
) -> TranslationResponse:
    safe_name = sanitize_filename(file.filename)
    try:
        ext = validate_audio_extension(safe_name)
        validate_content_type(file.content_type)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    temp_path = create_safe_temp_file(suffix=ext)
    try:
        total_bytes = 0
        max_bytes = settings.max_upload_size_bytes
        with temp_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File size exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB limit.",
                    )
                out.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded audio file is empty.")

        try:
            processed = decode_audio_file(temp_path)
        except AudioProcessingError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        app_cfg = settings_repo.get_settings(db)
        if auto_detect or (language_override and language_override.strip().lower() == "auto"):
            effective_override = None
        else:
            effective_override = language_override or (
                None if app_cfg.auto_language_detection else app_cfg.language_override
            )
        selected_model_name = app_cfg.selected_model
        selected_beam_size = settings.BEAM_SIZE
        if performance_profile:
            rec = model_manager.recommend_model(
                language=effective_override,
                duration_seconds=processed.duration_seconds,
                profile=performance_profile,
            )
            selected_model_name = rec["recommended_model"]
            selected_beam_size = int(rec.get("beam_size", settings.BEAM_SIZE))

        tgt_code = (target_language or "en").split("-")[0].lower()

        if source_type == "upload" or tgt_code != "en" or auto_detect:
            import asyncio

            try:
                src_res = await speech_engine.transcribe_source_audio(
                    samples=processed.samples,
                    duration_seconds=processed.duration_seconds,
                    is_silent=processed.is_silent,
                    language_override=effective_override,
                    vad_enabled=app_cfg.vad_enabled,
                    model_name=selected_model_name,  # type: ignore[arg-type]
                    beam_size=selected_beam_size,
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail="The translation service encountered an error while processing the audio.",
                ) from exc

            detected_primary = src_res.language_metadata.primary_language
            combined_orig = src_res.original_text
            if not combined_orig:
                combined_translated = ""
                val_status = "empty"
            elif detected_primary == tgt_code:
                combined_translated = combined_orig
                val_status = "valid"
            elif tgt_code == "en":
                combined_translated, val_status = await speech_engine.translate_text_or_audio(
                    original_text=combined_orig,
                    detected_lang=detected_primary,
                    samples=processed.samples,
                    grammar_correction=app_cfg.grammar_correction,
                    enable_fallback=app_cfg.enable_fallback_translation,
                )
            else:
                fb = await asyncio.to_thread(
                    fallback_translator.translate_text,
                    combined_orig,
                    detected_primary,
                    tgt_code,
                )
                combined_translated = (fb.translated_text or combined_orig).strip()
                val_status = "valid" if fb.available and fb.translated_text else "uncertain"

            segments_schema = [
                SegmentSchema(
                    segment_index=s.segment_index,
                    start_time=s.start_time,
                    end_time=s.end_time,
                    detected_language=s.detected_language,
                    language_probability=s.language_probability,
                    original_text=s.original_text,
                    english_text=combined_translated if len(src_res.segments) == 1 else s.original_text,
                    is_final=True,
                    validation_status=val_status,
                )
                for s in src_res.segments
            ]
            from app.services.text_processor import count_words_and_chars

            words, chars = count_words_and_chars(combined_translated)
            result_status = "no_speech" if not combined_orig else ("completed" if val_status == "valid" else "partial_warning")
            result_meta = src_res.language_metadata
            result_dur = src_res.audio_duration_seconds
            result_ms = src_res.processing_time_ms
            result_model = src_res.model_name
            result_device = src_res.model_device
            result_text = combined_translated
        else:
            try:
                result = await speech_engine.translate_audio(
                    samples=processed.samples,
                    duration_seconds=processed.duration_seconds,
                    is_silent=processed.is_silent,
                    language_override=effective_override,
                    grammar_correction=app_cfg.grammar_correction,
                    vad_enabled=app_cfg.vad_enabled,
                    model_name=selected_model_name,  # type: ignore[arg-type]
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail="The translation service encountered an error while processing the audio.",
                ) from exc

            segments_schema = [
                SegmentSchema(
                    segment_index=s.segment_index,
                    start_time=s.start_time,
                    end_time=s.end_time,
                    detected_language=s.detected_language,
                    language_probability=s.language_probability,
                    english_text=s.english_text,
                    is_final=s.is_final,
                    validation_status=s.validation_status,
                    user_notice=s.user_notice,
                )
                for s in result.segments
            ]
            result_text = result.english_text
            result_meta = result.language_metadata
            result_dur = result.audio_duration_seconds
            result_ms = result.processing_time_ms
            result_model = result.model_name
            result_device = result.model_device
            words = result.word_count
            chars = result.character_count
            result_status = result.status

        should_save = app_cfg.save_history if save_to_history is None else save_to_history
        session_id: str | None = None
        saved = False
        if should_save and result_text:
            created = translation_repo.create_session(
                db,
                HistoryCreateRequest(
                    title=title or safe_name,
                    source_type=source_type,  # type: ignore[arg-type]
                    detected_languages=result_meta.detected_languages,
                    original_english_text=result_text,
                    audio_duration_seconds=result_dur,
                    processing_time_ms=result_ms,
                    model_name=result_model,
                    model_device=result_device,
                    processing_status=result_status,
                    segments=segments_schema,
                ),
            )
            session_id = created.id
            saved = True

        return TranslationResponse(
            session_id=session_id,
            english_text=result_text,
            output_language="en",
            segments=segments_schema,
            language_metadata=LanguageMetadataSchema(
                primary_language=result_meta.primary_language,
                primary_language_name=result_meta.primary_language_name,
                detected_languages=result_meta.detected_languages,
                is_mixed_language=result_meta.is_mixed_language,
                confidence=result_meta.confidence,
                low_confidence=result_meta.low_confidence,
            ),
            audio_duration_seconds=result_dur,
            processing_time_ms=result_ms,
            model_name=result_model,
            model_device=result_device,
            word_count=words,
            character_count=chars,
            status=result_status,
            saved_to_history=saved,
        )
    finally:
        cleanup_temp_files([temp_path])


@router.post("/translate", response_model=TranslationResponse)
async def translate_recorded_audio(
    file: UploadFile = File(...),
    language_override: str | None = Form(default=None),
    save_to_history: bool | None = Form(default=None),
    title: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> TranslationResponse:
    return await _handle_audio_translation(
        file=file,
        source_type="microphone",
        language_override=language_override,
        save_to_history=save_to_history,
        title=title,
        db=db,
    )


@router.post("/upload", response_model=TranslationResponse)
async def translate_uploaded_audio(
    file: UploadFile = File(...),
    language_override: str | None = Form(default=None),
    save_to_history: bool | None = Form(default=None),
    title: str | None = Form(default=None),
    performance_profile: str = Form(default="auto"),
    target_language: str = Form(default="en"),
    auto_detect: bool = Form(default=True),
    db: Session = Depends(get_db),
) -> TranslationResponse:
    return await _handle_audio_translation(
        file=file,
        source_type="upload",
        language_override=language_override,
        save_to_history=save_to_history,
        title=title,
        db=db,
        performance_profile=performance_profile,
        target_language=target_language,
        auto_detect=auto_detect,
    )


@router.post("/translate/text", response_model=TextTranslationResponse)
async def translate_live_text(payload: TextTranslationRequest) -> TextTranslationResponse:
    """Translate interim or finalized transcript text across all 30 directed pairs locally."""
    import asyncio

    t0 = time.perf_counter()
    raw_lang = (payload.source_language or "auto").strip().lower()
    base_lang = raw_lang.split("-")[0] if raw_lang != "auto" else "auto"

    if base_lang in {"en", "ta", "te", "kn", "ml", "hi"}:
        resolved_lang = base_lang
    else:
        hint = (
            conversation_memory.infer_recent_language_for_speaker(payload.session_id, payload.speaker)
            if payload.session_id
            else None
        )
        resolved_lang = infer_lang_code_from_script(payload.text, hint=hint)

    target_lang = payload.target_language
    if target_lang == "en":
        translated_text, val_status = await speech_engine.translate_text_or_audio(
            original_text=payload.text,
            detected_lang=resolved_lang,
            samples=None,
            grammar_correction=payload.grammar_correction,
            enable_fallback=True,
        )
    else:
        fb = await asyncio.to_thread(
            fallback_translator.translate_text,
            payload.text,
            resolved_lang,
            target_lang,
        )
        translated_text = (fb.translated_text or "").strip() if fb.available else ""
        if not translated_text:
            translated_text = "Unable to reliably translate this speech segment."
            val_status = "uncertain"
        else:
            val_status = "valid"
            if resolved_lang == "en" and target_lang == "en":
                translated_text = normalize_english_text(translated_text, grammar_correction=payload.grammar_correction)

    q_report = validate_translation_quality(
        source_text=payload.text,
        translated_text=translated_text,
        source_lang=resolved_lang,
        target_lang=target_lang,
    )
    if val_status == "valid" and not q_report.is_acceptable:
        val_status = q_report.status

    if payload.is_final and payload.session_id and val_status != "uncertain":
        conversation_memory.add_turn(
            payload.session_id,
            ConversationTurn(
                utterance_id=payload.utterance_id or f"utt-{int(t0 * 1000)}",
                speaker=payload.speaker,
                source_lang=resolved_lang,
                target_lang=target_lang,
                original_text=payload.text.strip(),
                translated_text=translated_text,
            ),
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if resolved_lang == target_lang and val_status == "valid":
        engine_name = "same-language-passthrough"
    elif target_lang == "en" and fallback_translator._it2_model is not None and resolved_lang != "en":
        engine_name = "indictrans2"
    elif fallback_translator._model is not None:
        engine_name = "nllb-200"
    else:
        engine_name = "local-fallback"

    return TextTranslationResponse(
        original_text=payload.text.strip(),
        english_text=translated_text,
        translated_text=translated_text,
        detected_language=resolved_lang,
        target_language=target_lang,
        validation_status=val_status,
        confidence_label=q_report.confidence_label,
        quality_issues=q_report.issues,
        is_final=payload.is_final,
        processing_time_ms=elapsed_ms,
        translator_engine=engine_name,
        request_seq=payload.request_seq,
        utterance_id=payload.utterance_id,
        speaker=payload.speaker,
    )


@router.post("/conversation/reset")
async def reset_conversation_memory(session_id: str) -> dict:
    """Clear bounded conversation memory for a session."""
    conversation_memory.reset_session(session_id)
    return {"status": "reset", "session_id": session_id}
