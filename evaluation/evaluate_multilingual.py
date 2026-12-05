from __future__ import annotations

import asyncio
import json
import sys
import wave
from pathlib import Path

import numpy as np
from gtts import gTTS

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.services.audio_processor import decode_audio_file  # noqa: E402
from app.services.model_manager import model_manager  # noqa: E402
from app.services.speech_engine import speech_engine  # noqa: E402

TEST_AUDIO_DIR = ROOT / "test_audio"
TEST_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

SCENARIOS = [
    {
        "id": "ex01_english",
        "category": "English",
        "parts": [("Hello everyone. Today I am going to explain my project.", "en")],
        "reference": "Hello everyone. Today I am going to explain my project.",
    },
    {
        "id": "ex02_tamil",
        "category": "Tamil",
        "parts": [("என்னுடைய பெயர் சுகுமாரன். நான் ஒரு மென்பொருள் உருவாக்குநர்.", "ta")],
        "reference": "My name is Sugumaran. I am a software developer.",
    },
    {
        "id": "ex03_telugu",
        "category": "Telugu",
        "parts": [("నేను రేపు కాలేజీకి వెళ్తాను.", "te")],
        "reference": "I will go to college tomorrow.",
    },
    {
        "id": "ex04_malayalam",
        "category": "Malayalam",
        "parts": [("ഞാൻ ഇന്ന് ഒരു പുതിയ പ്രോജക്റ്റ് ആരംഭിക്കുന്നു.", "ml")],
        "reference": "I am starting a new project today.",
    },
    {
        "id": "ex05_hindi",
        "category": "Hindi",
        "parts": [("मुझे आज अपना प्रोजेक्ट पूरा करना है।", "hi")],
        "reference": "I need to complete my project today.",
    },
    {
        "id": "ex06_tamil_english",
        "category": "Tamil + English",
        "parts": [("எனக்கு", "ta"), ("tomorrow morning interview", "en"), ("இருக்கு.", "ta")],
        "reference": "I have an interview tomorrow morning.",
    },
    {
        "id": "ex07_hindi_english",
        "category": "Hindi + English",
        "parts": [("मुझे आज", "hi"), ("office", "en"), ("जाना है लेकिन", "hi"), ("meeting cancel", "en"), ("हो गई।", "hi")],
        "reference": "I need to go to the office today, but the meeting has been cancelled.",
    },
    {
        "id": "ex08_telugu_english",
        "category": "Telugu + English",
        "parts": [("నేను", "te"), ("tomorrow project submit", "en"), ("చేయాలి.", "te")],
        "reference": "I need to submit the project tomorrow.",
    },
    {
        "id": "ex09_malayalam_english",
        "category": "Malayalam + English",
        "parts": [("എനിക്ക് നാളെ ഒരു", "ml"), ("meeting", "en"), ("ഉണ്ട്.", "ml")],
        "reference": "I have a meeting tomorrow.",
    },
    {
        "id": "ex10_ta_hi_en",
        "category": "Tamil + Hindi + English",
        "parts": [
            ("எனக்கு இந்த", "ta"),
            ("project complete", "en"),
            ("பண்ணணும்", "ta"),
            ("लेकिन मेरे पास", "hi"),
            ("time", "en"),
            ("नहीं है.", "hi"),
        ],
        "reference": "I need to complete this project, but I do not have time.",
    },
    {
        "id": "ex11_all_five",
        "category": "All Five Languages",
        "parts": [
            ("Hello everyone.", "en"),
            ("இன்று நான் ஒரு project பற்றி பேசப் போகிறேன்.", "ta"),
            ("ఇది చాలా ఉపయోగకరమైనది.", "te"),
            ("यह बहुत अच्छा है.", "hi"),
            ("എനിക്ക് ഇത് ഇഷ്ടമാണ്.", "ml"),
        ],
        "reference": "Hello everyone. Today, I am going to talk about a project. It is very useful. It is very good. I like it.",
    },
]


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def generate_audio_samples() -> None:
    tmp_mp3 = TEST_AUDIO_DIR / "_tmp_part.mp3"
    pause = np.zeros(int(16000 * 0.25), dtype=np.float32)

    for sc in SCENARIOS:
        wav_path = TEST_AUDIO_DIR / f"{sc['id']}.wav"
        if wav_path.exists():
            continue
        chunks: list[np.ndarray] = []
        for text, lang in sc["parts"]:
            tts = gTTS(text=text, lang=lang)
            tts.save(str(tmp_mp3))
            decoded = decode_audio_file(tmp_mp3)
            chunks.append(decoded.samples)
            chunks.append(pause)
        combined = np.concatenate(chunks)
        _write_wav(wav_path, combined, 16000)
    if tmp_mp3.exists():
        tmp_mp3.unlink()

    # Also create a 2-second silent WAV to verify hallucination prevention
    silent_path = TEST_AUDIO_DIR / "ex12_silence.wav"
    if not silent_path.exists():
        _write_wav(silent_path, np.zeros(16000 * 2, dtype=np.float32), 16000)


async def run_evaluation() -> None:
    generate_audio_samples()
    await model_manager.ensure_loaded("small")

    results = []
    for sc in SCENARIOS:
        wav_path = TEST_AUDIO_DIR / f"{sc['id']}.wav"
        processed = decode_audio_file(wav_path)
        res = await speech_engine.translate_audio(
            samples=processed.samples,
            duration_seconds=processed.duration_seconds,
            is_silent=processed.is_silent,
        )
        rtf = round(res.processing_time_ms / 1000.0 / max(res.audio_duration_seconds, 0.01), 3)
        entry = {
            "id": sc["id"],
            "category": sc["category"],
            "reference": sc["reference"],
            "output": res.english_text,
            "detected_language": res.language_metadata.primary_language,
            "detected_languages": res.language_metadata.detected_languages,
            "duration_s": res.audio_duration_seconds,
            "processing_ms": res.processing_time_ms,
            "rtf": rtf,
            "status": res.status,
        }
        results.append(entry)
        print(f"[{sc['id']}] ({sc['category']}) -> {res.english_text} [lang={entry['detected_language']}, rtf={rtf}]")

    silent_proc = decode_audio_file(TEST_AUDIO_DIR / "ex12_silence.wav")
    silent_res = await speech_engine.translate_audio(
        samples=silent_proc.samples,
        duration_seconds=silent_proc.duration_seconds,
        is_silent=silent_proc.is_silent,
    )
    results.append({
        "id": "ex12_silence",
        "category": "Silence",
        "reference": "",
        "output": silent_res.english_text,
        "detected_language": silent_res.language_metadata.primary_language,
        "detected_languages": [],
        "duration_s": silent_res.audio_duration_seconds,
        "processing_ms": silent_res.processing_time_ms,
        "rtf": 0.0,
        "status": silent_res.status,
    })
    print(f"[ex12_silence] -> '{silent_res.english_text}' [status={silent_res.status}]")

    out_path = ROOT / "evaluation" / "results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved evaluation results to {out_path}")


if __name__ == "__main__":
    asyncio.run(run_evaluation())
