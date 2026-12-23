from __future__ import annotations

import json
import os
import statistics
import struct
import sys
import threading
import time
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
from app.services.fallback_translator import fallback_translator
from app.services.metrics import CpuWindowSampler, get_process_memory_mb
from benchmarks.benchmark_models import compute_wer_cer

CORPUS_DIR = BACKEND_DIR / "benchmark_corpus_150"
DIAG_IDS = [
    "en_01", "en_15", "en_25",
    "ta_01", "ta_15", "ta_25",
    "hi_01", "hi_15", "hi_25",
    "te_01", "te_15", "te_25",
    "ml_01", "ml_15", "ml_25",
]


def eval_15_clips(model_dir: str, label: str) -> dict:
    manifest = {item["id"]: item for item in json.loads((CORPUS_DIR / "manifest.json").read_text(encoding="utf-8"))}
    t_load = time.perf_counter()
    m = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
    list(m.transcribe(np.zeros(8000, dtype=np.float32), beam_size=1, temperature=0.0, vad_filter=False)[0])
    load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)

    cpu = CpuWindowSampler()
    per_lang: dict[str, dict] = {}
    all_wers, all_cers, all_rtfs, all_ms = [], [], [], []
    lang_ok = 0

    for idx, cid in enumerate(DIAG_IDS, start=1):
        item = manifest[cid]
        proc = decode_audio_file(CORPUS_DIR / item["file"], target_sample_rate=16000)
        t0 = time.perf_counter()
        segs, info = m.transcribe(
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
        ms = (time.perf_counter() - t0) * 1000.0
        rtf = (ms / 1000.0) / max(0.01, proc.duration_seconds)
        wer, cer = compute_wer_cer(item["text"], hyp)
        det = getattr(info, "language", None)
        if det == item["lang"]:
            lang_ok += 1

        all_wers.append(wer)
        all_cers.append(cer)
        all_rtfs.append(rtf)
        all_ms.append(ms)
        d = per_lang.setdefault(item["lang"], {"wers": [], "cers": [], "rtfs": [], "ms": [], "ok": 0, "n": 0})
        d["wers"].append(wer)
        d["cers"].append(cer)
        d["rtfs"].append(rtf)
        d["ms"].append(ms)
        d["n"] += 1
        if det == item["lang"]:
            d["ok"] += 1
        print(f"[{label} {idx}/15] {cid} det={det} wer={wer}% cer={cer}% ms={round(ms,1)}", flush=True)

    rss, peak = get_process_memory_mb()
    cpu_pct = cpu.sample_percent()
    del m

    return {
        "model": label,
        "load_ms": load_ms,
        "peak_ram_mb": peak,
        "rss_mb": rss,
        "cpu_pct": cpu_pct,
        "overall_wer_pct": round(statistics.mean(all_wers), 2),
        "overall_cer_pct": round(statistics.mean(all_cers), 2),
        "overall_rtf": round(statistics.mean(all_rtfs), 3),
        "overall_ms": round(statistics.mean(all_ms), 2),
        "lang_detect_pct": round((lang_ok / len(DIAG_IDS)) * 100.0, 2),
        "per_language": {
            k: {
                "mean_wer_pct": round(statistics.mean(v["wers"]), 2),
                "mean_cer_pct": round(statistics.mean(v["cers"]), 2),
                "mean_rtf": round(statistics.mean(v["rtfs"]), 3),
                "mean_ms": round(statistics.mean(v["ms"]), 2),
                "lang_detect_pct": round((v["ok"] / v["n"]) * 100.0, 2),
            }
            for k, v in sorted(per_lang.items())
        },
    }


def run_matched_ws(client: TestClient, audio_file: str) -> dict:
    proc = decode_audio_file(CORPUS_DIR / audio_file, target_sample_rate=16000)
    pcm16 = (np.clip(proc.samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

    with client.websocket_connect("/ws/translate") as ws:
        ws.send_json({"type": "start_session"})
        while ws.receive_json()["type"] != "model_ready":
            pass

        events: list[tuple[float, dict]] = []
        stop_rx = threading.Event()
        t0 = time.perf_counter()

        def rx():
            while not stop_rx.is_set():
                try:
                    m = ws.receive_json()
                    events.append((time.perf_counter(), m))
                    if m.get("type") in ("session_completed", "error"):
                        break
                except Exception:
                    break

        th = threading.Thread(target=rx, daemon=True)
        th.start()

        for seq, off in enumerate(range(0, len(pcm16), 6400), 1):
            ws.send_bytes(struct.pack("<HHI", 0x4C56, 0, seq) + pcm16[off : off + 6400])
            rem = (t0 + seq * 0.2) - time.perf_counter()
            if rem > 0:
                time.sleep(rem)

        t_stop = time.perf_counter()
        ws.send_json({"type": "stop"})
        th.join(timeout=60.0)
        stop_rx.set()

        first_partial_ms = None
        seg_trans_t: dict[str, float] = {}
        seg_xlate_t: dict[str, float] = {}
        completed = None
        completed_ms = None

        for ts, m in events:
            mt = m.get("type")
            sid = m.get("segment_id")
            if mt == "transcription_partial" and first_partial_ms is None:
                first_partial_ms = round((ts - t0) * 1000.0, 2)
            elif mt == "transcription_final" and sid:
                seg_trans_t[sid] = round((ts - t_stop) * 1000.0, 2)
            elif mt == "translation_final" and sid:
                seg_xlate_t[sid] = round((ts - t_stop) * 1000.0, 2)
            elif mt == "session_completed":
                completed = m
                completed_ms = round((ts - t_stop) * 1000.0, 2)

        matched_segments = []
        for sid, tr_ms in seg_trans_t.items():
            xl_ms = seg_xlate_t.get(sid)
            matched_segments.append({
                "segment_id": sid,
                "trans_after_stop_ms": tr_ms,
                "xlate_after_stop_ms": xl_ms,
                "overhead_ms": round(xl_ms - tr_ms, 2) if xl_ms is not None else None,
            })

        return {
            "file": audio_file,
            "audio_dur_s": round(proc.duration_seconds, 2),
            "gap_count": completed["gap_count"] if completed else -1,
            "first_partial_ms": first_partial_ms,
            "segments_count": len(matched_segments),
            "first_seg_xlate_ms": matched_segments[0]["xlate_after_stop_ms"] if matched_segments else None,
            "last_seg_xlate_ms": matched_segments[-1]["xlate_after_stop_ms"] if matched_segments else None,
            "session_completed_after_stop_ms": completed_ms,
            "matched_segments": matched_segments,
            "english_text": completed["english_text"] if completed else "",
        }


def main() -> None:
    base_15 = eval_15_clips(str(settings.model_cache_path / "whisper-base-int8"), "whisper-base-int8")
    small_15 = eval_15_clips(str(settings.model_cache_path / "whisper-small-int8"), "whisper-small-int8")

    ws_results = {}
    with TestClient(app) as client:
        client.get("/api/health")
        fallback_translator._ensure_loaded()
        ws_results["small_en_01"] = run_matched_ws(client, "en_01.mp3")
        client.post("/api/model/load", json={"model_name": "base", "preferred_device": "cpu"})
        ws_results["base_en_01"] = run_matched_ws(client, "en_01.mp3")
        ws_results["base_ta_01"] = run_matched_ws(client, "ta_01.mp3")

    out = BACKEND_DIR / "benchmark_phase6_2_results.json"
    out.write_text(
        json.dumps({"base_15": base_15, "small_15": small_15, "ws_matched": ws_results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
