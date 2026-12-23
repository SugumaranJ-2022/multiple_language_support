from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

from fastapi.testclient import TestClient

os.environ["APP_ENV"] = "test"
os.environ["SAVE_HISTORY"] = "false"

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.engines.hybrid_asr_router import HybridASRRouter
from app.main import app
from app.services.model_manager import model_manager
from app.services.streaming_service import MAX_RAM_UNPROCESSED_BYTES, StreamingSession


def test_hybrid_asr_router_defaults_and_routing() -> None:
    router = HybridASRRouter()
    assert router.experimental_enabled is False

    prev_auto = settings.ENABLE_AUTO_MODEL_ROUTING
    try:
        settings.ENABLE_AUTO_MODEL_ROUTING = True
        assert router.resolve_route("en").model_id == "base"
        assert router.resolve_route("ta").model_id == "small"
        assert router.resolve_route("te").is_experimental is False
        assert router.resolve_route("ml").is_experimental is False
    finally:
        settings.ENABLE_AUTO_MODEL_ROUTING = prev_auto


def test_continuous_speech_buffer_30s_to_5min_stability() -> None:
    """Verify bounded RAM buffer + disk spooling across 30s, 1m, 3m, and 5m continuous speech."""
    session = StreamingSession()
    frame_pcm = b"\x01\x00" * 3200  # 200ms frame (6400 bytes)
    checkpoints = {150: "30s", 300: "1m", 900: "3m", 1500: "5m"}

    for seq in range(1, 1501):
        pkt = struct.pack("<HHI", 0x4C56, 0, seq) + frame_pcm
        session.append_packet(pkt)
        assert len(session.unprocessed_buffer) <= MAX_RAM_UNPROCESSED_BYTES
        if seq in checkpoints:
            assert session.gap_count == 0
            assert session.received_frames == seq
            if seq >= 900:
                assert session.spooled_bytes > 0

    session.cleanup()
    assert session.spool_path is None


def test_dev_eval_utility_lifecycle() -> None:
    clip = BACKEND_DIR / "benchmark_corpus_150" / "en_01.mp3"
    if not clip.exists():
        return

    with TestClient(app) as client:
        # Consent must be True
        r_no = client.post(
            "/api/dev/eval/recordings",
            files={"file": ("en_01.mp3", clip.read_bytes(), "audio/mpeg")},
            data={"consent": "false"},
        )
        assert r_no.status_code == 400

        # Save with consent=true
        r_ok = client.post(
            "/api/dev/eval/recordings",
            files={"file": ("en_01.mp3", clip.read_bytes(), "audio/mpeg")},
            data={
                "consent": "true",
                "expected_languages": "en",
                "expected_native_text": "Hello, my name is Arun and I am calling from Chennai.",
                "expected_english_text": "Hello, my name is Arun and I am calling from Chennai.",
            },
        )
        assert r_ok.status_code == 200
        rec_id = r_ok.json()["id"]

        r_list = client.get("/api/dev/eval/recordings")
        assert r_list.status_code == 200
        assert any(item["id"] == rec_id for item in r_list.json()["recordings"])

        r_run = client.post(f"/api/dev/eval/recordings/{rec_id}/run")
        assert r_run.status_code == 200
        eval_data = r_run.json()
        assert "en" in eval_data["detected_languages"]
        assert eval_data["stt_ms"] > 0

        r_del = client.delete(f"/api/dev/eval/recordings/{rec_id}")
        assert r_del.status_code == 200
