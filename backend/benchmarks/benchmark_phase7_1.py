from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["MODEL_OFFLINE_MODE"] = "true"
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from faster_whisper import WhisperModel
from app.core.config import settings
from app.main import app
from app.services.audio_processor import decode_audio_file
from app.services.fallback_translator import fallback_translator
from app.services.metrics import CpuWindowSampler, get_process_memory_mb
from app.services.model_manager import model_manager
from benchmarks.benchmark_phase6_2 import run_matched_ws

CORPUS_DIR = BACKEND_DIR / "benchmark_corpus_150"


def test_vocab_hallucination() -> dict:
    m = WhisperModel(str(settings.model_cache_path / "whisper-small-int8"), device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
    proc = decode_audio_file(CORPUS_DIR / "ta_15.mp3", target_sample_rate=16000)
    vocab = settings.CONTEXTUAL_VOCABULARY
    s0, _ = m.transcribe(proc.samples, language="ta", beam_size=1, temperature=0.0, vad_filter=True, repetition_penalty=1.10, no_repeat_ngram_size=3, initial_prompt=None)
    t0 = " ".join(s.text.strip() for s in s0)
    s1, _ = m.transcribe(proc.samples, language="ta", beam_size=1, temperature=0.0, vad_filter=True, repetition_penalty=1.10, no_repeat_ngram_size=3, initial_prompt=vocab)
    t1 = " ".join(s.text.strip() for s in s1)
    del m
    hallucinated = any(term.lower() in t1.lower() for term in ("srm", "artificial intelligence", "machine learning", "computer science"))
    return {"clip": "ta_15.mp3", "without_vocab": t0, "with_vocab": t1, "hallucinated_vocab_terms": hallucinated}


def main() -> None:
    vocab_check = test_vocab_hallucination()
    print("Vocab hallucination check:", vocab_check, flush=True)

    silence_sweep = []
    window_sweep = []
    auto_5lang = []

    with TestClient(app) as client:
        client.get("/api/health")
        fallback_translator._ensure_loaded()
        client.post("/api/model/load", json={"model_name": "base", "preferred_device": "cpu"})

        # 1. Silence endpoint sweep on Base INT8 en_01.mp3
        for ms in (500, 650, 750, 1000):
            settings.SILENCE_ENDPOINT_MS = ms
            r = run_matched_ws(client, "en_01.mp3")
            r["silence_ms"] = ms
            silence_sweep.append(r)
            print(f"[Silence {ms}ms] segs={r['segments_count']} partial={r['first_partial_ms']}ms last_xlate={r['last_seg_xlate_ms']}ms", flush=True)

        settings.SILENCE_ENDPOINT_MS = 750

        # 2. Incremental window sweep (3s, 5s, 7s) on Base INT8 en_01.mp3
        for win_s in (3.0, 5.0, 7.0):
            settings.STREAM_WINDOW_SECONDS = win_s
            settings.STREAM_MAX_WINDOW_SECONDS = win_s
            r = run_matched_ws(client, "en_01.mp3")
            r["max_window_s"] = win_s
            window_sweep.append(r)
            print(f"[Window {win_s}s] segs={r['segments_count']} partial={r['first_partial_ms']}ms last_xlate={r['last_seg_xlate_ms']}ms", flush=True)

        settings.STREAM_WINDOW_SECONDS = 10.0
        settings.STREAM_MAX_WINDOW_SECONDS = 12.0

        # 3. 5-language Auto Mode with restored SILENCE_ENDPOINT_MS=750
        settings.ENABLE_AUTO_MODEL_ROUTING = True
        model_manager.get_routed_model_sync("en")
        model_manager.get_routed_model_sync("ta")
        for lang in ("en", "ta", "hi", "te", "ml"):
            cpu = CpuWindowSampler()
            r = run_matched_ws(client, f"{lang}_01.mp3")
            rss, peak = get_process_memory_mb()
            r["lang"] = lang
            r["rss_mb"] = rss
            r["peak_ram_mb"] = peak
            r["cpu_pct"] = cpu.sample_percent()
            auto_5lang.append(r)
            print(f"[Auto 750ms {lang}_01] segs={r['segments_count']} partial={r['first_partial_ms']}ms last_xlate={r['last_seg_xlate_ms']}ms gaps={r['gap_count']}", flush=True)

    out_path = BACKEND_DIR / "benchmark_phase7_1_results.json"
    out_path.write_text(
        json.dumps({"vocab_check": vocab_check, "silence_sweep": silence_sweep, "window_sweep": window_sweep, "auto_5lang_750ms": auto_5lang}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
