from __future__ import annotations

import io
import struct
import wave
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.security import sanitize_filename, validate_audio_extension
from app.database.session import init_db
from app.main import app
from app.services.audio_processor import AudioProcessingError, decode_audio_file, decode_pcm16_bytes
from app.services.english_validator import validate_english_output
from app.services.streaming_service import (
    StreamingSession,
    find_lowest_energy_cut_sample,
    find_silence_endpoint_sample,
    parse_audio_packet,
)
from app.services.text_processor import (
    compute_local_agreement,
    count_words_and_chars,
    deduplicate_overlap,
    normalize_english_text,
)


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


def _make_wav_bytes(duration_sec: float = 1.0, freq_hz: float = 0.0) -> bytes:
    sr = 16000
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    samples = (0.2 * np.sin(2 * np.pi * freq_hz * t) * 32767.0).astype(np.int16) if freq_hz > 0 else np.zeros(int(sr * duration_sec), dtype=np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_health_and_languages(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["output_language"] == "en"

    langs = client.get("/api/languages").json()
    codes = {item["code"] for item in langs["languages"]}
    assert {"en", "ta", "te", "ml", "hi", "auto"}.issubset(codes)


def test_models_and_settings_crud(client: TestClient):
    m = client.get("/api/models")
    assert m.status_code == 200
    assert len(m.json()["models"]) == 5

    s = client.get("/api/settings")
    assert s.status_code == 200
    data = s.json()
    assert data["save_history"] is False

    data["grammar_correction"] = True
    put_res = client.put("/api/settings", json=data)
    assert put_res.status_code == 200
    assert put_res.json()["grammar_correction"] is True

    # Restore default
    data["grammar_correction"] = False
    client.put("/api/settings", json=data)


def test_history_crud_and_export(client: TestClient):
    create_res = client.post(
        "/api/history",
        json={
            "title": "Test Multilingual Session",
            "source_type": "microphone",
            "detected_languages": ["ta", "en"],
            "original_source_text": "எனக்கு tomorrow morning interview இருக்கு.",
            "original_english_text": "I have an interview tomorrow morning.",
            "audio_duration_seconds": 3.5,
            "processing_time_ms": 420.0,
            "model_name": "small",
            "model_device": "cpu",
            "segments": [
                {
                    "segment_index": 0,
                    "start_time": 0.0,
                    "end_time": 3.5,
                    "detected_language": "ta",
                    "language_probability": 0.91,
                    "original_text": "எனக்கு tomorrow morning interview இருக்கு.",
                    "english_text": "I have an interview tomorrow morning.",
                    "is_final": True,
                    "validation_status": "valid",
                }
            ],
        },
    )
    assert create_res.status_code == 201
    sess_id = create_res.json()["id"]
    assert create_res.json()["original_source_text"] == "எனக்கு tomorrow morning interview இருக்கு."

    list_res = client.get("/api/history", params={"search": "interview"})
    assert list_res.status_code == 200
    assert any(item["id"] == sess_id for item in list_res.json()["items"])

    patch_res = client.patch(
        f"/api/history/{sess_id}",
        json={
            "edited_source_text": "எனக்கு நாளை interview இருக்கு.",
            "edited_english_text": "I have an interview tomorrow at 9 AM.",
        },
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["edited_english_text"] == "I have an interview tomorrow at 9 AM."
    assert patch_res.json()["edited_source_text"] == "எனக்கு நாளை interview இருக்கு."

    for scope in ("english", "source", "both"):
        for fmt in ("txt", "json", "srt", "vtt", "pdf", "docx"):
            exp = client.get(f"/api/export/{sess_id}", params={"format": fmt, "scope": scope})
            assert exp.status_code == 200
            assert len(exp.content) > 0

    del_res = client.delete(f"/api/history/{sess_id}")
    assert del_res.status_code == 200


def test_security_and_validation_helpers():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert validate_audio_extension("sample.WAV") == ".wav"
    with pytest.raises(ValueError):
        validate_audio_extension("script.exe")


def test_english_validator():
    assert validate_english_output("I have an interview tomorrow.").is_valid_english
    assert not validate_english_output("எனக்கு interview இருக்கு").is_valid_english
    assert not validate_english_output("నేను రేపు వెళ్తాను").is_valid_english
    assert not validate_english_output("എനിക്ക് നാളെ meeting ഉണ്ട്").is_valid_english
    assert not validate_english_output("मुझे आज office जाना है").is_valid_english
    assert not validate_english_output("Enakku nalaikku interview irukku").is_valid_english
    assert not validate_english_output("My name is Sukumaran. I am a manpurul vuruvakunar.").is_valid_english
    assert not validate_english_output("Thank you for watching.", is_silent_audio=True).is_valid_english


def test_text_processor():
    assert normalize_english_text("hello world .  how are you", grammar_correction=True) == "Hello world. How are you."
    assert deduplicate_overlap("I need to go to the office", "to the office today.") == "today."
    words, chars = count_words_and_chars("Hello world.")
    assert words == 2 and chars == 12


def test_audio_processor_and_upload_validation(client: TestClient, tmp_path):
    wav_bytes = _make_wav_bytes(1.0, freq_hz=440.0)
    wav_path = tmp_path / "tone.wav"
    wav_path.write_bytes(wav_bytes)
    processed = decode_audio_file(wav_path)
    assert processed.sample_rate == 16000
    assert not processed.is_silent

    pcm = (np.ones(16000, dtype=np.int16) * 5000).tobytes()
    pcm_proc = decode_pcm16_bytes(pcm)
    assert pcm_proc.duration_seconds == pytest.approx(1.0, abs=0.01)

    with pytest.raises(AudioProcessingError):
        decode_pcm16_bytes(b"")

    # Unsupported format upload
    bad_res = client.post("/api/upload", files={"file": ("malware.exe", b"MZ...", "application/octet-stream")})
    assert bad_res.status_code == 415

    # Empty upload
    empty_res = client.post("/api/upload", files={"file": ("empty.wav", b"", "audio/wav")})
    assert empty_res.status_code == 400


def test_streaming_packet_parsing_and_adaptive_segmentation():
    pcm = (np.ones(1600, dtype=np.int16) * 1000).tobytes()
    header = struct.pack("<HHI", 0x4C56, 0, 7)
    seq, payload = parse_audio_packet(header + pcm)
    assert seq == 7
    assert payload == pcm

    # Build 4s speech + 1s silence at 16kHz -> should detect silence endpoint after min_window=3.0s
    speech = (np.sin(2 * np.pi * 300 * np.linspace(0, 4.0, 16000 * 4)) * 8000).astype(np.int16)
    silence = np.zeros(16000, dtype=np.int16)
    combined = np.concatenate([speech, silence]).tobytes()
    cut = find_silence_endpoint_sample(combined, 16000, min_window_sec=3.0, silence_ms=800, padding_ms=400)
    assert cut is not None and cut >= 16000 * 3

    # Continuous speech without silence -> find_lowest_energy_cut_sample returns valid cut within max window
    cont = (np.sin(2 * np.pi * 300 * np.linspace(0, 25.0, 16000 * 25)) * 8000).astype(np.int16).tobytes()
    low_cut = find_lowest_energy_cut_sample(cont, 16000, max_window_sec=25.0)
    assert 16000 * 20 <= low_cut <= 16000 * 25


def test_local_agreement_and_abnormal_repetition():
    agreed, tail = compute_local_agreement(
        "I am going to talk about a project",
        "I am going to talk about a new system today",
    )
    assert agreed == "I am going to talk about a"
    assert tail == "new system today"

    rep = validate_english_output("For what? For what? For what? For what? For what?")
    assert not rep.is_valid_english
    assert rep.status == "abnormal_repetition"


def test_streaming_session_gap_tracking_and_cleanup():
    sess = StreamingSession()
    sess.state = "recording"
    pcm = (np.ones(3200, dtype=np.int16) * 500).tobytes()
    sess.append_packet(struct.pack("<HHI", 0x4C56, 0, 1) + pcm)
    sess.append_packet(struct.pack("<HHI", 0x4C56, 0, 3) + pcm)  # Missing seq 2
    assert sess.gap_count == 1
    assert sess.total_samples_received == 6400
    sess.cleanup()
    assert sess.queued_seconds == 0.0


def test_websocket_continuous_streaming_real_audio(client: TestClient):
    repo_root = Path(__file__).resolve().parents[2]
    audio_path = repo_root / "test_audio" / "ex11_all_five.wav"
    if audio_path.exists():
        processed = decode_audio_file(audio_path)
        samples = processed.samples
    else:
        corpus_dir = Path(__file__).resolve().parents[1] / "benchmark_corpus_150"
        en_clip = corpus_dir / "en_01.mp3"
        ta_clip = corpus_dir / "ta_01.mp3"
        if not en_clip.exists() or not ta_clip.exists():
            pytest.skip("Neither ex11_all_five.wav nor benchmark_corpus_150 clips present")
        samples = np.concatenate([decode_audio_file(en_clip).samples, decode_audio_file(ta_clip).samples])

    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    frame_bytes = 3200 * 2  # 200ms frames

    with client.websocket_connect("/ws/translate") as ws:
        ws.send_json({"type": "start_session", "window_seconds": 10.0, "overlap_seconds": 2.0})
        started = ws.receive_json()
        assert started["type"] == "session_started"

        # Wait for model_ready
        while True:
            msg = ws.receive_json()
            if msg["type"] == "model_ready":
                break

        seq = 0
        for offset in range(0, len(pcm16), frame_bytes):
            seq += 1
            chunk = pcm16[offset : offset + frame_bytes]
            ws.send_bytes(struct.pack("<HHI", 0x4C56, 0, seq) + chunk)

        ws.send_json({"type": "stop"})

        seen_trans_final = False
        seen_xlate_final = False
        all_english: list[str] = []
        completed = None
        for _ in range(150):
            msg = ws.receive_json()
            if msg["type"] == "transcription_final":
                seen_trans_final = True
            elif msg["type"] == "translation_final":
                seen_xlate_final = True
                if msg.get("english_text"):
                    all_english.append(msg["english_text"])
            elif msg["type"] == "session_completed":
                completed = msg
                break

        assert completed is not None
        assert seen_trans_final
        assert seen_xlate_final
        assert completed["gap_count"] == 0
        assert completed["output_language"] == "en"
        assert len(completed["original_text"]) > 0
        combined_english = " ".join(all_english) + " " + completed["english_text"]
        if audio_path.exists():
            assert "project" in combined_english.lower()
        else:
            assert "chennai" in combined_english.lower() or "computer science" in combined_english.lower()


def test_text_translation_endpoint(client):
    r_en = client.post(
        "/api/translate/text",
        json={"text": "Hello everyone, this is a live test.", "source_language": "en-IN", "request_seq": 7},
    )
    assert r_en.status_code == 200
    data_en = r_en.json()
    assert data_en["english_text"] == "Hello everyone, this is a live test."
    assert data_en["detected_language"] == "en"
    assert data_en["request_seq"] == 7
    assert data_en["translator_engine"] == "same-language-passthrough"

    r_ta = client.post(
        "/api/translate/text",
        json={"text": "வணக்கம், என்ன செய்கிறாய்?", "source_language": "ta-IN", "is_final": True, "request_seq": 8},
    )
    assert r_ta.status_code == 200
    data_ta = r_ta.json()
    assert data_ta["detected_language"] == "ta"
    assert data_ta["request_seq"] == 8
    assert len(data_ta["english_text"]) > 0
    assert data_ta["processing_time_ms"] >= 0.0

    # Bidirectional EN -> HI and conversation reset
    r_hi = client.post(
        "/api/translate/text",
        json={
            "text": "I will meet you at 5 PM tomorrow.",
            "source_language": "en",
            "target_language": "hi",
            "session_id": "test-conv-1",
            "speaker": "A",
            "is_final": True,
        },
    )
    assert r_hi.status_code == 200
    d_hi = r_hi.json()
    assert d_hi["target_language"] == "hi"
    assert d_hi["confidence_label"] in ("high", "medium", "low")
    assert len(d_hi["translated_text"]) > 0

    r_reset = client.post("/api/conversation/reset", params={"session_id": "test-conv-1"})
    assert r_reset.status_code == 200
    assert r_reset.json()["status"] == "reset"


def test_quality_validator_and_conversation_memory():
    from app.services.conversation_memory import ConversationTurn, conversation_memory
    from app.services.quality_validator import validate_translation_quality

    ok = validate_translation_quality("I need 2 tickets.", "எனக்கு 2 டிக்கெட்டுகள் வேண்டும்.", "en", "ta")
    assert ok.is_acceptable
    assert ok.confidence_label == "high"

    bad_script = validate_translation_quality("Hello", "Hello", "en", "ta")
    assert not bad_script.is_acceptable
    assert bad_script.status == "script_mismatch"

    conversation_memory.add_turn(
        "mem-1",
        ConversationTurn(
            utterance_id="u1",
            speaker="A",
            source_lang="ta",
            target_lang="en",
            original_text="வணக்கம்",
            translated_text="Hello",
        ),
    )
    assert conversation_memory.infer_recent_language_for_speaker("mem-1", "A") == "ta"
    conversation_memory.reset_session("mem-1")
    assert conversation_memory.get_recent_turns("mem-1") == []

