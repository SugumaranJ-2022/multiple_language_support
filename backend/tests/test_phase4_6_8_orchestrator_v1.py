from __future__ import annotations

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.orchestrator import IntelligentModelOrchestrator
from app.main import app
from app.services.language_detector import build_language_metadata
from app.services.routing_policy import AudioSignals, BENCHMARK_WER_PRIORS, RoutingPolicy
from app.services.speech_engine import SourceTranscriptionResult, TranscribedSegment
from app.services.transcription_quality_service import TranscriptionQualityService


def _make_wav_bytes(duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n = int(duration_s * sample_rate)
    samples = np.zeros(n, dtype=np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_routing_policy_and_quality_service() -> None:
    assert BENCHMARK_WER_PRIORS["en"]["preferred"] == "base"
    assert BENCHMARK_WER_PRIORS["ta"]["preferred"] == "small"
    assert BENCHMARK_WER_PRIORS["hi"]["preferred"] == "small"

    policy = RoutingPolicy()
    clear_audio = AudioSignals(
        duration_seconds=3.0,
        rms_level=0.05,
        peak_level=0.4,
        snr_db_estimate=22.0,
        speech_activity_ratio=0.75,
        is_silent=False,
        is_clipped=False,
    )
    en_dec = policy.select_initial_model(clear_audio, detected_language="en", language_probability=0.95)
    assert en_dec.selected_model == "base"
    assert en_dec.path_type == "fast"

    noisy_audio = AudioSignals(
        duration_seconds=4.0,
        rms_level=0.03,
        peak_level=0.99,
        snr_db_estimate=4.0,
        speech_activity_ratio=0.4,
        is_silent=False,
        is_clipped=True,
    )
    noisy_dec = policy.select_initial_model(noisy_audio, detected_language="en", language_probability=0.95)
    assert noisy_dec.selected_model == "small"
    assert noisy_dec.path_type == "accuracy"

    qs = TranscriptionQualityService()
    silent_q = qs.evaluate("", 2.0, "unknown", no_speech_prob=0.95, is_silent_audio=True)
    assert silent_q.classification == "no_speech"
    assert silent_q.retry_recommended is False

    rep_q = qs.evaluate("hello hello hello hello hello hello", 3.0, "en", avg_logprob=-0.4)
    assert rep_q.classification == "poor"
    assert rep_q.retry_recommended is True


@pytest.mark.asyncio
async def test_orchestrator_silent_and_bounded_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    orch = IntelligentModelOrchestrator()

    # 1. Silent audio short-circuits with no retry
    silent = np.zeros(16000, dtype=np.float32)
    silent_res = await orch.process_audio(
        samples=silent,
        duration_seconds=1.0,
        rms_level=0.0,
        peak_level=0.0,
        is_silent=True,
        is_clipped=False,
    )
    assert silent_res.status == "no_speech"
    assert silent_res.retry_triggered is False

    # 2. Simulate Base repetition failure -> automatic bounded retry to Small
    calls: list[str] = []

    async def fake_transcribe(target: str, _samples: np.ndarray, duration_seconds: float) -> SourceTranscriptionResult:
        calls.append(target)
        if target == "base":
            return SourceTranscriptionResult(
                original_text="test test test test test test",
                segments=[TranscribedSegment(0, 0.0, duration_seconds, "en", 0.9, "test test test test test test", -1.4)],
                language_metadata=build_language_metadata(["en"], 0.9),
                audio_duration_seconds=duration_seconds,
                processing_time_ms=100.0,
                model_name="base",
                model_device="cpu",
                status="completed",
            )
        return SourceTranscriptionResult(
            original_text="The team meeting starts at ten AM.",
            segments=[
                TranscribedSegment(0, 0.0, duration_seconds, "en", 0.96, "The team meeting starts at ten AM.", -0.2)
            ],
            language_metadata=build_language_metadata(["en"], 0.96),
            audio_duration_seconds=duration_seconds,
            processing_time_ms=250.0,
            model_name="small",
            model_device="cpu",
            status="completed",
        )

    monkeypatch.setattr(orch, "_transcribe_with_model", fake_transcribe)
    t = np.linspace(0, 1.0, 16000, dtype=np.float32)
    tone = 0.2 * np.sin(2 * np.pi * 440 * t)
    noise = 0.001 * np.sin(2 * np.pi * 60 * t)
    speech = np.concatenate([noise, tone])
    res = await orch.process_audio(
        samples=speech,
        duration_seconds=2.0,
        rms_level=0.08,
        peak_level=0.2,
        is_silent=False,
        is_clipped=False,
        prefer_low_latency=True,
        translate_to_english=True,
    )
    assert len(calls) == 2
    assert res.retry_triggered is True
    assert res.selected_model == "small"
    assert res.status == "completed"
    assert "meeting starts at ten AM" in res.english_text


def test_v1_api_endpoints_and_metrics() -> None:
    with TestClient(app) as client:
        st = client.get("/api/v1/models/status")
        assert st.status_code == 200
        body = st.json()
        assert "whisper_base_int8" in body["models"]
        assert "whisper_small_int8" in body["models"]
        assert "nllb_200_int8" in body["models"]

        tr = client.post(
            "/api/v1/translation/english",
            json={"text": "நான் நாளை கல்லூரிக்கு செல்வேன்.", "source_language": "ta"},
        )
        assert tr.status_code == 200
        tr_json = tr.json()
        assert tr_json["target_language"] == "eng_Latn"
        assert tr_json["is_valid_english"] is True
        assert "college" in tr_json["english_text"].lower()

        wav = _make_wav_bytes(0.5)
        proc = client.post(
            "/api/v1/audio/process",
            files={"file": ("silence.wav", wav, "audio/wav")},
            data={"prefer_low_latency": "true"},
        )
        assert proc.status_code == 200
        assert proc.json()["processing_status"] == "no_speech"
        assert proc.json()["output_language"] == "en"

        trans = client.post(
            "/api/v1/audio/transcribe",
            files={"file": ("silence.wav", wav, "audio/wav")},
        )
        assert trans.status_code == 200
        assert trans.json()["status"] == "no_speech"

        met = client.get("/api/v1/metrics")
        assert met.status_code == 200
        met_json = met.json()
        assert "average_transcription_latency_ms" in met_json
        assert "model_usage_frequency" in met_json
        assert "resource_usage" in met_json
