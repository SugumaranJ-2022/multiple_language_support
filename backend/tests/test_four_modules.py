from __future__ import annotations

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.orchestrator import orchestrator
from app.main import app
from app.services.language_detector import build_language_metadata
from app.services.speech_engine import SourceTranscriptionResult, TranscribedSegment


def _make_tone_wav_bytes(duration_s: float = 0.6, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    t = np.linspace(0, duration_s, int(duration_s * sample_rate), dtype=np.float32)
    samples = (0.2 * np.sin(2 * np.pi * 440 * t) * 32767.0).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_four_dedicated_modules_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_transcribe(target: str, _samples: np.ndarray, duration_seconds: float) -> SourceTranscriptionResult:
        if target == "tiny":
            text = "test test test test test test"
            logprob = -1.4
        elif target == "base":
            text = "நான் நாளை கல்லூரிக்கு செல்வேன்."
            logprob = -0.35
        else:
            text = "நான் நாளை கல்லூரிக்கு செல்வேன்."
            logprob = -0.15
        return SourceTranscriptionResult(
            original_text=text,
            segments=[TranscribedSegment(0, 0.0, duration_seconds, "ta", 0.96, text, logprob)],
            language_metadata=build_language_metadata(["ta"], 0.96),
            audio_duration_seconds=duration_seconds,
            processing_time_ms=50.0,
            model_name=target,
            model_device="cpu",
            status="completed",
        )

    monkeypatch.setattr(orchestrator, "_transcribe_with_model", fake_transcribe)
    wav = _make_tone_wav_bytes()

    with TestClient(app) as client:
        for key, expected_model in (("tiny", "tiny"), ("base", "base"), ("small", "small")):
            r = client.post(
                f"/api/v1/modules/{key}/process",
                files={"file": ("sample.wav", wav, "audio/wav")},
            )
            assert r.status_code == 200
            data = r.json()
            assert data["selected_model"] == expected_model
            assert data["translation_engine"] == "nllb-200-distilled-int8"
            assert data["target_language"] == "eng_Latn"
            assert data["output_language"] == "en"
            assert bool(data["source_text"].strip())

        # Module 4: Auto-Best evaluates Tiny, Base, Small and selects the highest-quality output
        r_auto = client.post(
            "/api/v1/modules/auto-best/process",
            files={"file": ("sample.wav", wav, "audio/wav")},
        )
        assert r_auto.status_code == 200
        auto_data = r_auto.json()
        assert auto_data["module"] == "auto_best_tiny_base_small_nllb"
        assert auto_data["selected_model"] == "small"
        assert auto_data["output_language"] == "en"
        assert "கல்லூரிக்கு" in auto_data["source_text"]
        assert "college" in auto_data["english_text"].lower()
        assert len(auto_data["model_comparison"]) == 3
        assert [c["model"] for c in auto_data["model_comparison"]] == ["tiny", "base", "small"]
