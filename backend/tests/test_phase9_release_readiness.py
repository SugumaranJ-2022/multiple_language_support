from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

os.environ["APP_ENV"] = "test"
os.environ["SAVE_HISTORY"] = "false"

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.engines.whisper_cpp_engine import WhisperCppEngine
from app.main import app
from app.optimization.model_inspector import verify_model_integrity
from app.services.speech_engine import speech_engine


def test_model_integrity_and_endpoint() -> None:
    report = verify_model_integrity()
    assert report["all_ok"] is True
    for key in ("whisper-small-int8", "whisper-base-int8", "whisper-tiny-int8", "nllb-200-int8"):
        assert report["models"][key]["ok"] is True
        assert report["models"][key]["size_mb"] > 10.0

    with TestClient(app) as client:
        res = client.get("/api/model/integrity")
        assert res.status_code == 200
        assert res.json()["all_ok"] is True


def test_dev_eval_disabled_in_production_and_input_validation() -> None:
    prev_env = settings.APP_ENV
    try:
        with TestClient(app) as client:
            settings.APP_ENV = "production"
            r_prod = client.get("/api/dev/eval/recordings")
            assert r_prod.status_code == 403

            settings.APP_ENV = "development"
            r_bad_ext = client.post(
                "/api/dev/eval/recordings",
                files={"file": ("bad.exe", b"1234", "application/octet-stream")},
                data={"consent": "true"},
            )
            assert r_bad_ext.status_code == 400

            r_bad_id = client.delete("/api/dev/eval/recordings/../../etc")
            assert r_bad_id.status_code in (400, 404, 405)
            r_bad_chars = client.delete("/api/dev/eval/recordings/bad!id")
            assert r_bad_chars.status_code == 400
    finally:
        settings.APP_ENV = prev_env


def test_rapid_start_stop_cancel_and_missing_model_handling() -> None:
    engine = WhisperCppEngine()
    try:
        engine.load("nonexistent-model-xyz")
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass

    with TestClient(app) as client:
        with client.websocket_connect("/ws/translate") as ws:
            ws.send_json({"type": "start_session"})
            assert ws.receive_json()["type"] == "session_started"
            while ws.receive_json()["type"] != "model_ready":
                pass
            # Rapid stop immediately with empty audio
            ws.send_json({"type": "stop"})
            while True:
                m = ws.receive_json()
                if m["type"] == "session_completed":
                    assert m["gap_count"] == 0
                    break
            # Rapid start -> cancel
            ws.send_json({"type": "start_session"})
            assert ws.receive_json()["type"] == "session_started"
            while ws.receive_json()["type"] != "model_ready":
                pass
            ws.send_json({"type": "cancel"})
            assert ws.receive_json()["type"] == "session_cancelled"


async def test_silent_audio_returns_no_speech() -> None:
    silence = np.zeros(16000, dtype=np.float32)
    res = await speech_engine.transcribe_source_audio(silence, 1.0, is_silent=True)
    assert res.status == "no_speech"
    assert res.original_text == ""
