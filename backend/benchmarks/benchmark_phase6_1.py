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
from app.main import app
from app.services.audio_processor import decode_audio_file
from app.services.fallback_translator import fallback_translator
from app.services.model_manager import model_manager

CORPUS_DIR = BACKEND_DIR / "benchmark_corpus_150"


def run_paced_ws_once(client: TestClient, audio_file: str, trace_events: bool = False) -> dict:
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
        last_trans_after_stop_ms = None
        last_xlate_after_stop_ms = None
        completed_after_stop_ms = None
        trans_times: dict[str, float] = {}
        bypass_overheads: list[float] = []
        completed = None
        trace = []

        for ts, m in events:
            mt = m.get("type")
            seg_id = m.get("segment_id")
            if trace_events and mt != "audio_ack":
                trace.append({
                    "t_ms": round((ts - t0) * 1000.0, 2),
                    "after_stop_ms": round((ts - t_stop) * 1000.0, 2),
                    "type": mt,
                    "session_id": m.get("session_id"),
                    "segment_id": seg_id,
                    "seq": m.get("sequence"),
                    "text": (m.get("original_text") or m.get("english_text") or "")[:45],
                })
            if mt == "transcription_partial" and first_partial_ms is None:
                first_partial_ms = round((ts - t0) * 1000.0, 2)
            elif mt == "transcription_final":
                last_trans_after_stop_ms = round((ts - t_stop) * 1000.0, 2)
                if seg_id:
                    trans_times[seg_id] = ts
            elif mt == "translation_final":
                last_xlate_after_stop_ms = round((ts - t_stop) * 1000.0, 2)
                if seg_id and seg_id in trans_times:
                    bypass_overheads.append(round((ts - trans_times[seg_id]) * 1000.0, 2))
            elif mt == "session_completed":
                completed = m
                completed_after_stop_ms = round((ts - t_stop) * 1000.0, 2)

        return {
            "file": audio_file,
            "audio_dur_s": round(proc.duration_seconds, 2),
            "gap_count": completed["gap_count"] if completed else -1,
            "first_partial_ms": first_partial_ms,
            "last_trans_after_stop_ms": last_trans_after_stop_ms,
            "last_xlate_after_stop_ms": last_xlate_after_stop_ms,
            "completed_after_stop_ms": completed_after_stop_ms,
            "max_bypass_overhead_ms": max(bypass_overheads) if bypass_overheads else None,
            "english_text": completed["english_text"] if completed else "",
            "trace": trace,
        }


def main() -> None:
    results: dict = {}
    with TestClient(app) as client:
        client.get("/api/health")
        fallback_translator._ensure_loaded()

        # 1. Detailed segment trace + 5x warm en_01 runs on whisper-small-int8
        runs_5x = []
        for i in range(5):
            r = run_paced_ws_once(client, "en_01.mp3", trace_events=(i == 0))
            if i == 0:
                results["en_01_trace"] = r.pop("trace")
            else:
                r.pop("trace", None)
            runs_5x.append(r)
            print(f"[en_01 run {i+1}/5] partial={r['first_partial_ms']}ms trans={r['last_trans_after_stop_ms']}ms xlate={r['last_xlate_after_stop_ms']}ms overhead={r['max_bypass_overhead_ms']}ms", flush=True)

        results["en_01_5x_runs"] = runs_5x
        results["en_01_5x_summary"] = {
            "first_partial_median_ms": round(statistics.median(x["first_partial_ms"] for x in runs_5x if x["first_partial_ms"]), 2),
            "first_partial_max_ms": max(x["first_partial_ms"] for x in runs_5x if x["first_partial_ms"]),
            "final_xlate_median_ms": round(statistics.median(x["last_xlate_after_stop_ms"] for x in runs_5x), 2),
            "final_xlate_max_ms": max(x["last_xlate_after_stop_ms"] for x in runs_5x),
            "bypass_overhead_median_ms": round(statistics.median(x["max_bypass_overhead_ms"] for x in runs_5x if x["max_bypass_overhead_ms"] is not None), 2),
        }

        # 2. 4-model comparison on en_01.mp3 + ta_01.mp3
        model_comp = []
        for label, payload in [
            ("whisper-small-int8", {"url": "/api/model/load", "json": {"model_name": "small", "preferred_device": "cpu"}}),
            ("whisper-base-int8", {"url": "/api/model/load", "json": {"model_name": "base", "preferred_device": "cpu"}}),
            ("whisper-tiny-int8", {"url": "/api/model/load", "json": {"model_name": "tiny", "preferred_device": "cpu"}}),
            ("whisper-base-q5", {"url": "/api/model/profile", "json": {"profile": "lite", "preferred_device": "cpu"}}),
        ]:
            t_sw = time.perf_counter()
            resp = client.post(payload["url"], json=payload["json"])
            sw_ms = round((time.perf_counter() - t_sw) * 1000.0, 2)
            assert resp.status_code == 200, resp.text
            r_en = run_paced_ws_once(client, "en_01.mp3")
            r_ta = run_paced_ws_once(client, "ta_01.mp3")
            r_en.pop("trace", None)
            r_ta.pop("trace", None)
            entry = {"model": label, "switch_ms": sw_ms, "en": r_en, "ta": r_ta}
            model_comp.append(entry)
            print(f"[{label}] en_xlate={r_en['last_xlate_after_stop_ms']}ms | ta_xlate={r_ta['last_xlate_after_stop_ms']}ms", flush=True)
        results["model_comparison"] = model_comp

    out = BACKEND_DIR / "benchmark_phase6_1_results.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
