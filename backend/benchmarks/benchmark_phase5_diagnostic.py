from __future__ import annotations

import json
import os
import re
import statistics
import struct
import sys
import threading
import time
import unicodedata
from pathlib import Path

import numpy as np

os.environ["MODEL_OFFLINE_MODE"] = "true"
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from faster_whisper import WhisperModel

from app.core.config import settings
from app.main import app
from app.services.audio_processor import decode_audio_file
from app.services.fallback_translator import fallback_translator, has_native_indic_script
from benchmarks.benchmark_models import compute_wer_cer, levenshtein

CORPUS_DIR = BACKEND_DIR / "benchmark_corpus_150"
DIAG_IDS = [
    "en_01", "en_15", "en_25",
    "ta_01", "ta_15", "ta_25",
    "hi_01", "hi_15", "hi_25",
    "te_01", "te_15", "te_25",
    "ml_01", "ml_15", "ml_25",
]


def compute_raw_wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    ref_w = reference.strip().split()
    hyp_w = hypothesis.strip().split()
    wer = levenshtein(ref_w, hyp_w) / max(1, len(ref_w))
    ref_c = list(reference.strip().replace(" ", ""))
    hyp_c = list(hypothesis.strip().replace(" ", ""))
    cer = levenshtein(ref_c, hyp_c) / max(1, len(ref_c))
    return round(wer * 100.0, 2), round(cer * 100.0, 2)


def run_15_clip_diagnostic() -> list[dict]:
    manifest = {item["id"]: item for item in json.loads((CORPUS_DIR / "manifest.json").read_text(encoding="utf-8"))}
    fw = WhisperModel(
        str(settings.model_cache_path / "whisper-small-int8"),
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        local_files_only=True,
    )
    list(fw.transcribe(np.zeros(8000, dtype=np.float32), beam_size=1, temperature=0.0, vad_filter=False)[0])
    fallback_translator._ensure_loaded()

    rows = []
    for idx, cid in enumerate(DIAG_IDS, start=1):
        item = manifest[cid]
        proc = decode_audio_file(CORPUS_DIR / item["file"], target_sample_rate=16000)
        t0 = time.perf_counter()
        segs, info = fw.transcribe(
            proc.samples,
            task="transcribe",
            language=None,
            beam_size=1,
            temperature=0.0,
            vad_filter=True,
            repetition_penalty=1.10,
            no_repeat_ngram_size=3,
            condition_on_previous_text=False,
        )
        hyp = " ".join((s.text or "").strip() for s in segs).strip()
        stt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        det_lang = getattr(info, "language", None)
        det_prob = round(float(getattr(info, "language_probability", 0.0)), 3)

        raw_wer, raw_cer = compute_raw_wer_cer(item["text"], hyp)
        norm_wer, norm_cer = compute_wer_cer(item["text"], hyp)

        # Translation check
        t1 = time.perf_counter()
        if det_lang == "en":
            en_out = hyp
            xlate_engine = "bypass-english"
        elif has_native_indic_script(hyp, item["lang"]):
            fb = fallback_translator.translate_to_english(hyp, item["lang"])
            en_out = fb.translated_text or ""
            xlate_engine = "nllb-200-int8"
        else:
            t_segs, _ = fw.transcribe(
                proc.samples, task="translate", language=None, beam_size=1, temperature=0.0, vad_filter=False
            )
            en_out = " ".join((s.text or "").strip() for s in t_segs).strip()
            xlate_engine = "whisper-direct-translate"
        xlate_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        row = {
            "id": cid,
            "lang": item["lang"],
            "detected_lang": det_lang,
            "det_prob": det_prob,
            "dur_s": round(proc.duration_seconds, 2),
            "stt_ms": stt_ms,
            "xlate_ms": xlate_ms,
            "xlate_engine": xlate_engine,
            "raw_wer_pct": raw_wer,
            "raw_cer_pct": raw_cer,
            "norm_wer_pct": norm_wer,
            "norm_cer_pct": norm_cer,
            "ref": item["text"],
            "hyp": hyp,
            "en": en_out,
        }
        rows.append(row)
        print(
            f"[{idx}/15] {cid} det={det_lang}({det_prob}) norm_wer={norm_wer}% norm_cer={norm_cer}% "
            f"stt={stt_ms}ms xlate={xlate_ms}ms ({xlate_engine})",
            flush=True,
        )
    del fw
    return rows


def run_concurrent_ws_paced() -> dict:
    proc = decode_audio_file(CORPUS_DIR / "en_01.mp3", target_sample_rate=16000)
    pcm16 = (np.clip(proc.samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    frame_bytes = 3200 * 2

    with TestClient(app) as client:
        with client.websocket_connect("/ws/translate") as ws:
            ws.send_json({"type": "start_session", "window_seconds": 10.0, "overlap_seconds": 2.0})
            ws.receive_json()  # session_started
            while True:
                if ws.receive_json()["type"] == "model_ready":
                    break

            events: list[tuple[float, dict]] = []
            stop_rx = threading.Event()
            t_start = time.perf_counter()

            def reader():
                while not stop_rx.is_set():
                    try:
                        msg = ws.receive_json()
                        events.append((time.perf_counter(), msg))
                        if msg.get("type") in ("session_completed", "error"):
                            break
                    except Exception:
                        break

            rx_thread = threading.Thread(target=reader, daemon=True)
            rx_thread.start()

            seq = 0
            for offset in range(0, len(pcm16), frame_bytes):
                seq += 1
                ws.send_bytes(struct.pack("<HHI", 0x4C56, 0, seq) + pcm16[offset : offset + frame_bytes])
                rem = (t_start + seq * 0.2) - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)

            t_stop = time.perf_counter()
            ws.send_json({"type": "stop"})
            rx_thread.join(timeout=60.0)
            stop_rx.set()

            first_partial_ms = None
            final_trans_after_stop_ms = None
            final_xlate_after_stop_ms = None
            completed = None
            for ts, msg in events:
                mtype = msg.get("type")
                if mtype == "transcription_partial" and first_partial_ms is None:
                    first_partial_ms = round((ts - t_start) * 1000.0, 2)
                elif mtype == "transcription_final" and final_trans_after_stop_ms is None:
                    final_trans_after_stop_ms = round((ts - t_stop) * 1000.0, 2)
                elif mtype == "translation_final":
                    final_xlate_after_stop_ms = round((ts - t_stop) * 1000.0, 2)
                elif mtype == "session_completed":
                    completed = msg

            return {
                "audio_dur_s": round(proc.duration_seconds, 2),
                "frames_sent": seq,
                "gap_count": completed["gap_count"] if completed else -1,
                "first_partial_concurrent_ms": first_partial_ms,
                "final_trans_after_stop_ms": final_trans_after_stop_ms,
                "final_xlate_after_stop_ms": final_xlate_after_stop_ms,
                "partial_events_count": sum(1 for _, m in events if m.get("type") == "transcription_partial"),
                "english_text": completed["english_text"] if completed else "",
            }


def main() -> None:
    diag = run_15_clip_diagnostic()
    ws_conc = run_concurrent_ws_paced()
    out = BACKEND_DIR / "benchmark_phase5_diagnostic.json"
    out.write_text(json.dumps({"diagnostic_15": diag, "ws_paced_concurrent": ws_conc}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WS Concurrent Paced:", ws_conc, flush=True)


if __name__ == "__main__":
    main()
