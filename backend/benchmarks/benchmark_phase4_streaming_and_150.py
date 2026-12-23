from __future__ import annotations

import concurrent.futures
import json
import os
import statistics
import struct
import sys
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
from app.services.metrics import CpuWindowSampler, get_process_memory_mb
from benchmarks.benchmark_models import compute_wer_cer

CORPUS_DIR = BACKEND_DIR / "benchmark_corpus_150"
CHECKPOINT_PATH = BACKEND_DIR / "benchmark_phase4_checkpoint.jsonl"
PER_CLIP_TIMEOUT_SECONDS = int(os.environ.get("PER_CLIP_TIMEOUT_SECONDS", "120"))


def _run_ws_replay(samples: np.ndarray, paced: bool) -> dict:
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    frame_bytes = 3200 * 2  # 200ms frames
    audio_dur = round(len(samples) / 16000.0, 2)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/translate") as ws:
            ws.send_json({"type": "start_session", "window_seconds": 10.0, "overlap_seconds": 2.0})
            ws.receive_json()  # session_started
            while True:
                if ws.receive_json()["type"] == "model_ready":
                    break

            t_start = time.perf_counter()
            seq = 0
            for offset in range(0, len(pcm16), frame_bytes):
                seq += 1
                ws.send_bytes(struct.pack("<HHI", 0x4C56, 0, seq) + pcm16[offset : offset + frame_bytes])
                if paced:
                    target_t = t_start + (seq * 0.2)
                    rem = target_t - time.perf_counter()
                    if rem > 0:
                        time.sleep(rem)
            t_stop = time.perf_counter()
            ws.send_json({"type": "stop"})

            first_partial_ms = None
            final_trans_after_stop_ms = None
            final_xlate_after_stop_ms = None
            completed = None
            for _ in range(300):
                try:
                    msg = ws.receive_json()
                except Exception as exc:
                    print(f"[WS {('paced' if paced else 'burst')}] receive ended early: {exc}", flush=True)
                    break
                now = time.perf_counter()
                if msg["type"] == "transcription_partial" and first_partial_ms is None:
                    first_partial_ms = round((now - t_start) * 1000.0, 2)
                elif msg["type"] == "transcription_final" and final_trans_after_stop_ms is None:
                    final_trans_after_stop_ms = round((now - t_stop) * 1000.0, 2)
                elif msg["type"] == "translation_final":
                    final_xlate_after_stop_ms = round((now - t_stop) * 1000.0, 2)
                elif msg["type"] == "session_completed":
                    completed = msg
                    break
                elif msg["type"] == "error":
                    print(f"[WS {('paced' if paced else 'burst')}] error event: {msg}", flush=True)
                    break

            total_wall_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return {
                "mode": "paced" if paced else "burst",
                "audio_dur_s": audio_dur,
                "frames_sent": seq,
                "gap_count": completed["gap_count"] if completed else -1,
                "first_partial_ms": first_partial_ms,
                "final_trans_after_stop_ms": final_trans_after_stop_ms,
                "final_xlate_after_stop_ms": final_xlate_after_stop_ms,
                "total_wall_ms": total_wall_ms,
                "rtf": round((total_wall_ms / 1000.0) / max(0.01, audio_dur), 3),
                "detected_languages": completed["detected_languages"] if completed else [],
            }


def _load_checkpoint() -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not CHECKPOINT_PATH.exists():
        return done
    for line in CHECKPOINT_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            if "id" in row:
                done[row["id"]] = row
        except Exception:
            continue
    return done


def _transcribe_one_clip(model: WhisperModel, item: dict) -> dict:
    proc = decode_audio_file(CORPUS_DIR / item["file"], target_sample_rate=16000)
    t0 = time.perf_counter()
    segs, info = model.transcribe(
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
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rtf = round((ms / 1000.0) / max(0.01, proc.duration_seconds), 3)
    wer, cer = compute_wer_cer(item["text"], hyp)
    det_lang = getattr(info, "language", None)
    return {
        "id": item["id"],
        "lang": item["lang"],
        "duration_s": round(proc.duration_seconds, 2),
        "ms": ms,
        "rtf": rtf,
        "wer_pct": wer,
        "cer_pct": cer,
        "detected_lang": det_lang,
        "lang_ok": det_lang == item["lang"],
        "timed_out": False,
    }


def run_full_150_corpus(model_dir: str, label: str) -> dict:
    manifest = json.loads((CORPUS_DIR / "manifest.json").read_text(encoding="utf-8"))
    completed_map = _load_checkpoint()
    print(f"Resuming 150-clip corpus: {len(completed_map)}/{len(manifest)} clips already checkpointed.", flush=True)

    t_load = time.perf_counter()
    model = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=2, local_files_only=True)
    list(model.transcribe(np.zeros(8000, dtype=np.float32), beam_size=1, temperature=0.0, vad_filter=False)[0])
    load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)

    cpu_sampler = CpuWindowSampler()
    t_run_start = time.perf_counter()
    newly_done = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        for item in manifest:
            cid = item["id"]
            if cid in completed_map:
                continue
            fut = pool.submit(_transcribe_one_clip, model, item)
            try:
                row = fut.result(timeout=PER_CLIP_TIMEOUT_SECONDS)
            except concurrent.futures.TimeoutError:
                row = {
                    "id": cid,
                    "lang": item["lang"],
                    "duration_s": 0.0,
                    "ms": float(PER_CLIP_TIMEOUT_SECONDS * 1000),
                    "rtf": 99.0,
                    "wer_pct": 100.0,
                    "cer_pct": 100.0,
                    "detected_lang": None,
                    "lang_ok": False,
                    "timed_out": True,
                }
            completed_map[cid] = row
            with CHECKPOINT_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

            newly_done += 1
            elapsed = time.perf_counter() - t_run_start
            avg_per_clip = elapsed / max(1, newly_done)
            remaining = len(manifest) - len(completed_map)
            eta_s = round(avg_per_clip * remaining, 1)
            print(
                f"[{len(completed_map)}/{len(manifest)}] {cid} ({item['lang']}) "
                f"ms={row['ms']} rtf={row['rtf']} wer={row['wer_pct']}% | ETA={eta_s}s",
                flush=True,
            )

    rss_mb, peak_mb = get_process_memory_mb()
    cpu_pct = cpu_sampler.sample_percent()
    del model

    rows = [completed_map[item["id"]] for item in manifest if item["id"] in completed_map]
    per_lang: dict[str, dict] = {}
    for r in rows:
        d = per_lang.setdefault(r["lang"], {"wers": [], "cers": [], "rtfs": [], "ms": [], "lang_ok": 0, "n": 0, "timeouts": 0})
        d["wers"].append(r["wer_pct"])
        d["cers"].append(r["cer_pct"])
        d["rtfs"].append(r["rtf"])
        d["ms"].append(r["ms"])
        d["n"] += 1
        if r["lang_ok"]:
            d["lang_ok"] += 1
        if r.get("timed_out"):
            d["timeouts"] += 1

    return {
        "model": label,
        "clips": len(rows),
        "load_ms": load_ms,
        "peak_ram_mb": peak_mb,
        "rss_mb": rss_mb,
        "cpu_pct": cpu_pct,
        "overall_mean_wer_pct": round(statistics.mean(r["wer_pct"] for r in rows), 2),
        "overall_mean_cer_pct": round(statistics.mean(r["cer_pct"] for r in rows), 2),
        "overall_mean_rtf": round(statistics.mean(r["rtf"] for r in rows), 3),
        "overall_mean_ms": round(statistics.mean(r["ms"] for r in rows), 2),
        "lang_detect_accuracy_pct": round((sum(1 for r in rows if r["lang_ok"]) / max(1, len(rows))) * 100.0, 2),
        "per_language": {
            k: {
                "clips": v["n"],
                "timeouts": v["timeouts"],
                "mean_wer_pct": round(statistics.mean(v["wers"]), 2),
                "mean_cer_pct": round(statistics.mean(v["cers"]), 2),
                "mean_rtf": round(statistics.mean(v["rtfs"]), 3),
                "mean_ms": round(statistics.mean(v["ms"]), 2),
                "lang_detect_accuracy_pct": round((v["lang_ok"] / max(1, v["n"])) * 100.0, 2),
            }
            for k, v in sorted(per_lang.items())
        },
    }


def main() -> None:
    en_s = decode_audio_file(CORPUS_DIR / "en_01.mp3", target_sample_rate=16000).samples
    ta_s = decode_audio_file(CORPUS_DIR / "ta_01.mp3", target_sample_rate=16000).samples
    combo = np.concatenate([en_s, ta_s])

    print("Running WebSocket Paced (10s)...", flush=True)
    ws_paced = _run_ws_replay(en_s, paced=True)
    print("WS Paced:", ws_paced, flush=True)

    print("Running WebSocket Burst (19.25s)...", flush=True)
    ws_burst = _run_ws_replay(combo, paced=False)
    print("WS Burst:", ws_burst, flush=True)

    corpus_small = run_full_150_corpus(str(settings.model_cache_path / "whisper-small-int8"), "whisper-small-int8")

    report = {
        "ws_paced_10s": ws_paced,
        "ws_burst_19s": ws_burst,
        "corpus_150_whisper_small_int8": corpus_small,
    }
    out = BACKEND_DIR / "benchmark_phase4_results.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out}", flush=True)
    print("150-clip small-int8:", {k: v for k, v in corpus_small.items() if k != "per_language"}, flush=True)


if __name__ == "__main__":
    main()
