from __future__ import annotations

import asyncio
import json
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.config import settings
from app.core.logging import logger, session_id_ctx
from app.services.model_manager import model_manager
from app.services.streaming_service import StreamingSession

router = APIRouter(tags=["websocket"])

MAX_AUDIO_FRAME_BYTES = 1024 * 256  # 256 KB max single frame


def _is_origin_allowed(origin: str | None) -> bool:
    if not origin:
        return True
    allowed = settings.allowed_origins_list
    return origin in allowed or "*" in allowed


async def _send_safe(websocket: WebSocket, send_lock: asyncio.Lock, payload: dict) -> None:
    async with send_lock:
        await websocket.send_json(payload)


async def _transcription_worker(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    session_getter,
    stop_signal: asyncio.Event,
) -> None:
    """Stage 1 background worker: continuously transcribes queued audio without blocking WebSocket."""
    while not stop_signal.is_set():
        session: StreamingSession = session_getter()
        if session.state != "recording":
            try:
                await asyncio.wait_for(session.work_event.wait(), timeout=0.3)
            except asyncio.TimeoutError:
                continue
            session.work_event.clear()
            continue

        async with session.step_lock:
            if session.state != "recording":
                continue
            events = await session.step_transcription(is_final_flush=False)
        if events:
            for ev in events:
                await _send_safe(websocket, send_lock, ev)
                if ev.get("detected_languages"):
                    await _send_safe(
                        websocket,
                        send_lock,
                        {
                            "type": "language_detected",
                            "session_id": session.session_id,
                            "detected_languages": ev["detected_languages"],
                            "output_language": "en",
                        },
                    )
            await _send_safe(websocket, send_lock, session.get_queue_status())
        else:
            try:
                await asyncio.wait_for(session.work_event.wait(), timeout=0.25)
            except asyncio.TimeoutError:
                pass
            session.work_event.clear()


async def _translation_worker(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    session_getter,
    stop_signal: asyncio.Event,
) -> None:
    """Stage 2 background worker: translates transcribed segments independently into English."""
    while not stop_signal.is_set():
        session: StreamingSession = session_getter()
        try:
            job = await asyncio.wait_for(session.translation_queue.get(), timeout=0.25)
        except asyncio.TimeoutError:
            continue

        try:
            ev = await session.process_translation_job(job)
            if ev:
                await _send_safe(websocket, send_lock, ev)
        except Exception as exc:
            logger.error(f"Translation worker error: {exc}")
        finally:
            session.translation_queue.task_done()


@router.websocket("/ws/translate")
async def websocket_translate(websocket: WebSocket) -> None:
    origin = websocket.headers.get("origin")
    if not _is_origin_allowed(origin):
        await websocket.close(code=1008)
        return

    await websocket.accept()
    session = StreamingSession()
    token = session_id_ctx.set(session.session_id)
    send_lock = asyncio.Lock()
    worker_stop = asyncio.Event()

    trans_task = asyncio.create_task(
        _transcription_worker(websocket, send_lock, lambda: session, worker_stop)
    )
    xlate_task = asyncio.create_task(
        _translation_worker(websocket, send_lock, lambda: session, worker_stop)
    )
    logger.info("WebSocket client connected (dual-panel protocol v2.1).")

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                frame_bytes: bytes = message["bytes"]
                if len(frame_bytes) > MAX_AUDIO_FRAME_BYTES:
                    await _send_safe(
                        websocket,
                        send_lock,
                        {
                            "type": "error",
                            "session_id": session.session_id,
                            "message": "Audio frame exceeds maximum allowed size.",
                        },
                    )
                    continue

                if session.state == "recording":
                    q_status = session.append_packet(frame_bytes)
                    if session.received_frames % 5 == 0:
                        await _send_safe(websocket, send_lock, q_status)
                continue

            raw_text = message.get("text")
            if raw_text is None:
                continue

            try:
                data = json.loads(raw_text)
            except json.JSONDecodeError:
                await _send_safe(
                    websocket,
                    send_lock,
                    {
                        "type": "error",
                        "session_id": session.session_id,
                        "message": "Invalid JSON control message.",
                    },
                )
                continue

            msg_type = data.get("type")
            if msg_type == "ping":
                await _send_safe(
                    websocket,
                    send_lock,
                    {
                        "type": "pong",
                        "session_id": session.session_id,
                        "timestamp": time.time(),
                        "queued_seconds": session.queued_seconds,
                    },
                )

            elif msg_type == "start_session":
                session.cleanup()
                session = StreamingSession(
                    language_override=data.get("language_override"),
                    target_language=str(data.get("target_language") or "en"),
                    grammar_correction=bool(data.get("grammar_correction", settings.ENABLE_GRAMMAR_CORRECTION)),
                    vad_enabled=bool(data.get("vad_enabled", settings.VAD_ENABLED)),
                    vad_threshold=float(data.get("vad_threshold", settings.VAD_THRESHOLD)),
                    silence_duration_ms=int(data.get("silence_duration_ms", settings.SILENCE_ENDPOINT_MS)),
                    min_window_seconds=float(data.get("min_window_seconds", settings.STREAM_MIN_WINDOW_SECONDS)),
                    preferred_window_seconds=float(data.get("window_seconds", settings.STREAM_WINDOW_SECONDS)),
                    overlap_seconds=float(data.get("overlap_seconds", settings.STREAM_OVERLAP_SECONDS)),
                    enable_fallback=bool(data.get("enable_fallback", settings.ENABLE_FALLBACK_TRANSLATION)),
                    beam_size=int(data.get("beam_size", settings.BEAM_SIZE)),
                    enable_partials=bool(data.get("enable_partials", True)),
                )
                session_id_ctx.set(session.session_id)
                session.state = "recording"

                await _send_safe(
                    websocket,
                    send_lock,
                    {
                        "type": "session_started",
                        "protocol_version": session.protocol_version,
                        "session_id": session.session_id,
                        "output_language": "en",
                        "sample_rate": settings.SAMPLE_RATE,
                    },
                )

                model_status = model_manager.get_status()
                if model_status.state != "ready":
                    await _send_safe(
                        websocket,
                        send_lock,
                        {
                            "type": "model_loading",
                            "session_id": session.session_id,
                            "model_name": model_status.model_name,
                        },
                    )
                    await model_manager.ensure_loaded()

                ready_status = model_manager.get_status()
                await _send_safe(
                    websocket,
                    send_lock,
                    {
                        "type": "model_ready",
                        "session_id": session.session_id,
                        "model_name": ready_status.model_name,
                        "device": ready_status.device,
                    },
                )

            elif msg_type == "pause":
                if session.state == "recording":
                    session.state = "paused"
                    await _send_safe(
                        websocket,
                        send_lock,
                        {"type": "processing_status", "session_id": session.session_id, "status": "paused"},
                    )

            elif msg_type == "resume":
                if session.state == "paused":
                    session.state = "recording"
                    session.work_event.set()
                    await _send_safe(
                        websocket,
                        send_lock,
                        {"type": "processing_status", "session_id": session.session_id, "status": "recording"},
                    )

            elif msg_type == "stop":
                session.state = "stopping"
                await _send_safe(
                    websocket,
                    send_lock,
                    {
                        "type": "processing_status",
                        "session_id": session.session_id,
                        "status": "finalizing_transcription_and_translation",
                        "queued_seconds": session.queued_seconds,
                    },
                )

                # 1. Drain all remaining audio through Stage 1 transcription
                async with session.step_lock:
                    while session.queued_seconds > 0 or session.preliminary_original_text:
                        events = await session.step_transcription(is_final_flush=True)
                        for ev in events:
                            await _send_safe(websocket, send_lock, ev)
                        if not events and session.queued_seconds < 0.1:
                            break

                # 2. Wait for all pending Stage 2 English translations to complete
                await session.translation_queue.join()

                session.state = "completed"
                await _send_safe(
                    websocket,
                    send_lock,
                    {
                        "type": "session_completed",
                        "session_id": session.session_id,
                        "original_text": session.finalized_original_text,
                        "english_text": session.finalized_english_text,
                        "detected_languages": session.detected_languages,
                        "output_language": "en",
                        "gap_count": session.gap_count,
                        "uncertain_segments": session.uncertain_segments,
                        "total_samples_received": session.total_samples_received,
                    },
                )
                session.cleanup()

            elif msg_type == "cancel":
                session.state = "cancelled"
                session.cleanup()
                await _send_safe(
                    websocket,
                    send_lock,
                    {"type": "session_cancelled", "session_id": session.session_id},
                )

            else:
                await _send_safe(
                    websocket,
                    send_lock,
                    {
                        "type": "error",
                        "session_id": session.session_id,
                        "message": f"Unsupported message type '{msg_type}'.",
                    },
                )

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as exc:
        logger.error(f"WebSocket error: {exc}")
        try:
            await _send_safe(
                websocket,
                send_lock,
                {
                    "type": "error",
                    "session_id": session.session_id,
                    "message": "The streaming translation connection encountered an error.",
                },
            )
        except Exception:
            pass
    finally:
        worker_stop.set()
        session.work_event.set()
        for task in (trans_task, xlate_task):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        session.cleanup()
        session_id_ctx.reset(token)
