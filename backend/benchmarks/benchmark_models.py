from __future__ import annotations

import json
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.engines.whisper_cpp_engine import WHISPER_CPP_CATALOG, WhisperCppEngine
from app.optimization.hardware_detector import detect_hardware
from app.optimization.model_inspector import inspect_installed_models
from app.services.audio_processor import decode_audio_file
from app.services.metrics import CpuWindowSampler, get_process_memory_mb
from faster_whisper import WhisperModel

CORPUS_DIR = BACKEND_DIR / "benchmark_corpus_150"
PUNCT_RE = re.compile(r"[^\w\s\u0900-\u0D7F]+", re.UNICODE)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower().strip()
    text = PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


def levenshtein(seq_a: list[str], seq_b: list[str]) -> int:
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, tok_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, tok_b in enumerate(seq_b, start=1):
            cost = 0 if tok_a == tok_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    wer = levenshtein(ref_words, hyp_words) / max(1, len(ref_words))
    ref_chars = list(ref_norm.replace(" ", ""))
    hyp_chars = list(hyp_norm.replace(" ", ""))
    cer = levenshtein(ref_chars, hyp_chars) / max(1, len(ref_chars))
    return round(wer * 100.0, 2), round(cer * 100.0, 2)


def _select_clips(per_lang: int = 2) -> list[dict]:
    manifest = json.loads((CORPUS_DIR / "manifest.json").read_text(encoding="utf-8"))
    by_lang: dict[str, list[dict]] = {}
    for item in manifest:
        lang = item["lang"]
        by_lang.setdefault(lang, [])
        if len(by_lang[lang]) < per_lang:
            proc = decode_audio_file(CORPUS_DIR / item["file"], target_sample_rate=settings.SAMPLE_RATE)
            by_lang[lang].append({**item, "processed": proc})
    selected: list[dict] = []
    for lang in ("en", "ta", "te", "ml", "hi"):
        selected.extend(by_lang.get(lang, []))
    return selected


def _summarize_latencies(latencies_ms: list[float]) -> dict:
    if not latencies_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    s = sorted(latencies_ms)
    p95_idx = min(len(s) - 1, max(0, int(0.95 * (len(s) - 1))))
    return {
        "mean_ms": round(statistics.mean(s), 2),
        "median_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[p95_idx], 2),
        "min_ms": round(s[0], 2),
        "max_ms": round(s[-1], 2),
    }


def benchmark_faster_whisper(model_key: str, model_arg: str, size_mb: float, clips: list[dict]) -> dict:
    hw = detect_hardware()
    threads = hw.recommended_cpu_threads
    t_load = time.perf_counter()
    model = WhisperModel(
        model_arg,
        device="cpu",
        compute_type="int8",
        cpu_threads=threads,
        download_root=str(settings.model_cache_path),
        local_files_only=True,
    )
    # Warm-up
    import numpy as np
    list(model.transcribe(np.zeros(8000, dtype=np.float32), beam_size=1, temperature=0.0, vad_filter=False)[0])
    load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)

    cpu_sampler = CpuWindowSampler()
    latencies: list[float] = []
    rtfs: list[float] = []
    wers: list[float] = []
    cers: list[float] = []
    per_lang: dict[str, dict] = {}

    for clip in clips:
        proc = clip["processed"]
        t0 = time.perf_counter()
        segs, _ = model.transcribe(
            proc.samples,
            task="transcribe",
            language=clip["lang"],
            beam_size=1,
            temperature=0.0,
            vad_filter=True,
            condition_on_previous_text=False,
            word_timestamps=False,
        )
        hyp = " ".join((s.text or "").strip() for s in segs).strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rtf = (elapsed_ms / 1000.0) / max(0.01, proc.duration_seconds)
        wer, cer = compute_wer_cer(clip["text"], hyp)
        latencies.append(elapsed_ms)
        rtfs.append(rtf)
        wers.append(wer)
        cers.append(cer)
        per_lang.setdefault(clip["lang"], {"wers": [], "cers": [], "rtfs": [], "ms": []})
        per_lang[clip["lang"]]["wers"].append(wer)
        per_lang[clip["lang"]]["cers"].append(cer)
        per_lang[clip["lang"]]["rtfs"].append(rtf)
        per_lang[clip["lang"]]["ms"].append(elapsed_ms)

    rss_mb, peak_mb = get_process_memory_mb()
    cpu_pct = cpu_sampler.sample_percent()
    del model

    return {
        "model": model_key,
        "engine": "faster_whisper",
        "weight_size_mb": size_mb,
        "load_ms": load_ms,
        "peak_ram_mb": peak_mb,
        "rss_mb": rss_mb,
        "cpu_pct": cpu_pct,
        "mean_rtf": round(statistics.mean(rtfs), 3),
        "mean_wer_pct": round(statistics.mean(wers), 2),
        "mean_cer_pct": round(statistics.mean(cers), 2),
        "latency": _summarize_latencies(latencies),
        "per_language": {
            k: {
                "mean_wer_pct": round(statistics.mean(v["wers"]), 2),
                "mean_cer_pct": round(statistics.mean(v["cers"]), 2),
                "mean_rtf": round(statistics.mean(v["rtfs"]), 3),
                "mean_ms": round(statistics.mean(v["ms"]), 2),
            }
            for k, v in per_lang.items()
        },
    }


def benchmark_whisper_cpp(model_key: str, clips: list[dict]) -> dict:
    engine = WhisperCppEngine()
    resolved = engine.resolve_ggml_path(model_key)
    if resolved is None:
        return {"model": model_key, "engine": "whisper_cpp", "status": "NOT TESTED", "reason": "GGML file not found"}

    hw = detect_hardware()
    threads = hw.recommended_cpu_threads
    size_mb = round(resolved.stat().st_size / (1024.0 * 1024.0), 2)
    load_ms = engine.load(model_key, n_threads=threads)

    cpu_sampler = CpuWindowSampler()
    latencies: list[float] = []
    rtfs: list[float] = []
    wers: list[float] = []
    cers: list[float] = []
    per_lang: dict[str, dict] = {}

    for clip in clips:
        proc = clip["processed"]
        res = engine.transcribe(proc.samples, task="transcribe", language=clip["lang"], temperature=0.0)
        elapsed_ms = res.processing_time_ms
        rtf = (elapsed_ms / 1000.0) / max(0.01, proc.duration_seconds)
        wer, cer = compute_wer_cer(clip["text"], res.text)
        latencies.append(elapsed_ms)
        rtfs.append(rtf)
        wers.append(wer)
        cers.append(cer)
        per_lang.setdefault(clip["lang"], {"wers": [], "cers": [], "rtfs": [], "ms": []})
        per_lang[clip["lang"]]["wers"].append(wer)
        per_lang[clip["lang"]]["cers"].append(cer)
        per_lang[clip["lang"]]["rtfs"].append(rtf)
        per_lang[clip["lang"]]["ms"].append(elapsed_ms)

    rss_mb, peak_mb = get_process_memory_mb()
    cpu_pct = cpu_sampler.sample_percent()
    engine.unload()

    return {
        "model": model_key,
        "engine": "whisper_cpp",
        "weight_size_mb": size_mb,
        "load_ms": load_ms,
        "peak_ram_mb": peak_mb,
        "rss_mb": rss_mb,
        "cpu_pct": cpu_pct,
        "mean_rtf": round(statistics.mean(rtfs), 3),
        "mean_wer_pct": round(statistics.mean(wers), 2),
        "mean_cer_pct": round(statistics.mean(cers), 2),
        "latency": _summarize_latencies(latencies),
        "per_language": {
            k: {
                "mean_wer_pct": round(statistics.mean(v["wers"]), 2),
                "mean_cer_pct": round(statistics.mean(v["cers"]), 2),
                "mean_rtf": round(statistics.mean(v["rtfs"]), 3),
                "mean_ms": round(statistics.mean(v["ms"]), 2),
            }
            for k, v in per_lang.items()
        },
    }


def main() -> None:
    clips = _select_clips(per_lang=2)
    results = {
        "hardware": detect_hardware().to_dict(),
        "storage": inspect_installed_models(),
        "clips_tested": len(clips),
        "runs": [],
    }

    cache = settings.model_cache_path
    # Whisper.cpp Q5_1 models
    for cpp_key in ("tiny-q5_1", "base-q5_1", "small-q5_1"):
        results["runs"].append(benchmark_whisper_cpp(cpp_key, clips))

    # Faster-Whisper permanent INT8 models
    for fw_key in ("tiny", "base", "small"):
        int8_dir = cache / f"whisper-{fw_key}-int8"
        if (int8_dir / "model.bin").exists():
            sz = round(sum(p.stat().st_size for p in int8_dir.rglob("*") if p.is_file()) / (1024.0 * 1024.0), 2)
            results["runs"].append(benchmark_faster_whisper(f"fw-{fw_key}-int8", str(int8_dir), sz, clips))

    out_path = BACKEND_DIR / "benchmark_optimization_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved benchmark results to {out_path}")
    for r in results["runs"]:
        print(r.get("model"), r.get("engine"), "size_mb=", r.get("weight_size_mb"), "rtf=", r.get("mean_rtf"), "wer=", r.get("mean_wer_pct"), "cer=", r.get("mean_cer_pct"))


if __name__ == "__main__":
    main()
