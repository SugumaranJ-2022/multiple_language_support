from __future__ import annotations

import asyncio
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.engines.whisper_cpp_engine import WhisperCppEngine
from app.services.audio_processor import decode_audio_file
from app.services.fallback_translator import fallback_translator
from app.services.metrics import CpuWindowSampler, get_process_memory_mb
from app.services.speech_engine import speech_engine
from benchmarks.benchmark_models import compute_wer_cer
from faster_whisper import WhisperModel

CORPUS_DIR = BACKEND_DIR / "benchmark_corpus_150"


def compute_bleu4(reference: str, hypothesis: str) -> float:
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    if not hyp_tokens or not ref_tokens:
        return 0.0
    precisions = []
    for n in range(1, 5):
        ref_ngrams = Counter(tuple(ref_tokens[i : i + n]) for i in range(max(0, len(ref_tokens) - n + 1)))
        hyp_ngrams = Counter(tuple(hyp_tokens[i : i + n]) for i in range(max(0, len(hyp_tokens) - n + 1)))
        overlap = sum(min(c, ref_ngrams[g]) for g, c in hyp_ngrams.items())
        total = max(1, sum(hyp_ngrams.values()))
        precisions.append((overlap + 1e-9) / (total + 1e-9))
    bp = 1.0 if len(hyp_tokens) > len(ref_tokens) else math.exp(1.0 - len(ref_tokens) / max(1, len(hyp_tokens)))
    score = bp * math.exp(sum(math.log(max(p, 1e-9)) for p in precisions) / 4.0)
    return round(score * 100.0, 2)


def compute_chrf(reference: str, hypothesis: str, n: int = 6, beta: float = 2.0) -> float:
    ref = reference.strip()
    hyp = hypothesis.strip()
    if not ref or not hyp:
        return 0.0
    f_scores = []
    for k in range(1, n + 1):
        ref_ng = Counter(ref[i : i + k] for i in range(max(0, len(ref) - k + 1)))
        hyp_ng = Counter(hyp[i : i + k] for i in range(max(0, len(hyp) - k + 1)))
        overlap = sum(min(c, ref_ng[g]) for g, c in hyp_ng.items())
        prec = overlap / max(1, sum(hyp_ng.values()))
        rec = overlap / max(1, sum(ref_ng.values()))
        if prec + rec == 0:
            f_scores.append(0.0)
        else:
            f_scores.append((1 + beta**2) * prec * rec / ((beta**2) * prec + rec))
    return round((sum(f_scores) / len(f_scores)) * 100.0, 2)


def load_5lang_clips() -> list[dict]:
    manifest = json.loads((CORPUS_DIR / "manifest.json").read_text(encoding="utf-8"))
    seen = set()
    clips = []
    for item in manifest:
        if item["lang"] not in seen:
            seen.add(item["lang"])
            proc = decode_audio_file(CORPUS_DIR / item["file"], target_sample_rate=16000)
            clips.append({**item, "processed": proc})
    return sorted(clips, key=lambda x: ("en", "ta", "te", "ml", "hi").index(x["lang"]))


def benchmark_threads(clips: list[dict]) -> list[dict]:
    model_dir = str(settings.model_cache_path / "whisper-small-int8")
    test_clips = [c for c in clips if c["lang"] in ("en", "ta")]
    out = []
    for threads in (1, 2, 3, 4):
        t_load = time.perf_counter()
        m = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=threads, local_files_only=True)
        list(m.transcribe(np.zeros(8000, dtype=np.float32), beam_size=1, temperature=0.0, vad_filter=False)[0])
        load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)
        rtfs = []
        lat_ms = []
        for c in test_clips:
            t0 = time.perf_counter()
            segs, _ = m.transcribe(c["processed"].samples, language=c["lang"], beam_size=1, temperature=0.0, vad_filter=True)
            list(segs)
            ms = (time.perf_counter() - t0) * 1000.0
            lat_ms.append(ms)
            rtfs.append((ms / 1000.0) / c["processed"].duration_seconds)
        out.append({
            "threads": threads,
            "load_ms": load_ms,
            "mean_ms": round(statistics.mean(lat_ms), 2),
            "mean_rtf": round(statistics.mean(rtfs), 3),
        })
        del m
    return out


def benchmark_beams(clips: list[dict]) -> list[dict]:
    model_dir = str(settings.model_cache_path / "whisper-small-int8")
    m = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
    list(m.transcribe(np.zeros(8000, dtype=np.float32), beam_size=1, temperature=0.0, vad_filter=False)[0])
    out = []
    for beam in (1, 2, 3, 5):
        wers, cers, rtfs, lats = [], [], [], []
        for c in clips:
            t0 = time.perf_counter()
            segs, _ = m.transcribe(c["processed"].samples, language=c["lang"], beam_size=beam, temperature=0.0, vad_filter=True)
            hyp = " ".join((s.text or "").strip() for s in segs).strip()
            ms = (time.perf_counter() - t0) * 1000.0
            w, ce = compute_wer_cer(c["text"], hyp)
            wers.append(w)
            cers.append(ce)
            lats.append(ms)
            rtfs.append((ms / 1000.0) / c["processed"].duration_seconds)
        out.append({
            "beam_size": beam,
            "mean_wer_pct": round(statistics.mean(wers), 2),
            "mean_cer_pct": round(statistics.mean(cers), 2),
            "mean_ms": round(statistics.mean(lats), 2),
            "mean_rtf": round(statistics.mean(rtfs), 3),
        })
    del m
    return out


def benchmark_pipelines(clips: list[dict]) -> list[dict]:
    en_ref = next(c["text"] for c in clips if c["lang"] == "en")
    ta_clip = next(c for c in clips if c["lang"] == "ta")
    hi_clip = next(c for c in clips if c["lang"] == "hi")
    test_set = [ta_clip, hi_clip]

    results = []
    fw_dir = str(settings.model_cache_path / "whisper-small-int8")
    fw_model = WhisperModel(fw_dir, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
    list(fw_model.transcribe(np.zeros(8000, dtype=np.float32), beam_size=1, temperature=0.0, vad_filter=False)[0])

    # Pipeline B: Faster-Whisper INT8 + NLLB-200 CT2 INT8
    t_nllb = time.perf_counter()
    fallback_translator._ensure_loaded()
    nllb_load_ms = round((time.perf_counter() - t_nllb) * 1000.0, 2)
    b_stt, b_xl, b_tot, b_rtf = [], [], [], []
    b_samples = []
    for c in test_set:
        t0 = time.perf_counter()
        segs, _ = fw_model.transcribe(c["processed"].samples, language=c["lang"], beam_size=1, temperature=0.0, vad_filter=True)
        orig = " ".join((s.text or "").strip() for s in segs).strip()
        stt_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        res = fallback_translator.translate_to_english(orig, c["lang"])
        xl_ms = (time.perf_counter() - t1) * 1000.0
        tot = stt_ms + xl_ms
        b_stt.append(stt_ms)
        b_xl.append(xl_ms)
        b_tot.append(tot)
        b_rtf.append((tot / 1000.0) / c["processed"].duration_seconds)
        b_samples.append({"lang": c["lang"], "en": res.translated_text})
    results.append({
        "pipeline": "B: Faster-Whisper INT8 + NLLB-200 CT2 INT8",
        "xlate_load_ms": nllb_load_ms,
        "mean_stt_ms": round(statistics.mean(b_stt), 2),
        "mean_xlate_ms": round(statistics.mean(b_xl), 2),
        "mean_total_ms": round(statistics.mean(b_tot), 2),
        "mean_rtf": round(statistics.mean(b_rtf), 3),
        "outputs": b_samples,
    })

    # Pipeline C: Whisper direct English translation
    c_tot, c_rtf, c_samples = [], [], []
    for c in test_set:
        t0 = time.perf_counter()
        segs, _ = fw_model.transcribe(c["processed"].samples, task="translate", beam_size=1, temperature=0.0, vad_filter=True)
        en = " ".join((s.text or "").strip() for s in segs).strip()
        tot = (time.perf_counter() - t0) * 1000.0
        c_tot.append(tot)
        c_rtf.append((tot / 1000.0) / c["processed"].duration_seconds)
        c_samples.append({"lang": c["lang"], "en": en})
    results.append({
        "pipeline": "C: Faster-Whisper INT8 direct translate",
        "xlate_load_ms": 0.0,
        "mean_stt_ms": 0.0,
        "mean_xlate_ms": round(statistics.mean(c_tot), 2),
        "mean_total_ms": round(statistics.mean(c_tot), 2),
        "mean_rtf": round(statistics.mean(c_rtf), 3),
        "outputs": c_samples,
    })
    del fw_model

    # Pipeline D: Whisper.cpp base-q5_1 + NLLB-200 CT2 INT8
    cpp = WhisperCppEngine()
    cpp.load("base-q5_1", n_threads=4)
    d_stt, d_xl, d_tot, d_rtf, d_samples = [], [], [], [], []
    for c in test_set:
        res_stt = cpp.transcribe(c["processed"].samples, task="transcribe", language=c["lang"], temperature=0.0)
        t1 = time.perf_counter()
        res_xl = fallback_translator.translate_to_english(res_stt.text, c["lang"])
        xl_ms = (time.perf_counter() - t1) * 1000.0
        tot = res_stt.processing_time_ms + xl_ms
        d_stt.append(res_stt.processing_time_ms)
        d_xl.append(xl_ms)
        d_tot.append(tot)
        d_rtf.append((tot / 1000.0) / c["processed"].duration_seconds)
        d_samples.append({"lang": c["lang"], "en": res_xl.translated_text})
    cpp.unload()
    results.append({
        "pipeline": "D: Whisper.cpp base-q5_1 + NLLB-200 CT2 INT8",
        "xlate_load_ms": nllb_load_ms,
        "mean_stt_ms": round(statistics.mean(d_stt), 2),
        "mean_xlate_ms": round(statistics.mean(d_xl), 2),
        "mean_total_ms": round(statistics.mean(d_tot), 2),
        "mean_rtf": round(statistics.mean(d_rtf), 3),
        "outputs": d_samples,
    })

    # Score chrF/BLEU of Pipeline B vs Pipeline C on Tamil/Hindi (using EN-aligned reference check)
    # Note: manifest ta_01 & hi_01 share Sukumaran/SRM Chennai meaning
    return results


async def test_mixed_language_segmentation(clips: list[dict]) -> dict:
    en_c = next(c for c in clips if c["lang"] == "en")
    ta_c = next(c for c in clips if c["lang"] == "ta")
    hi_c = next(c for c in clips if c["lang"] == "hi")
    concat = np.concatenate([en_c["processed"].samples, ta_c["processed"].samples, hi_c["processed"].samples])
    dur = round(len(concat) / 16000.0, 2)
    res = await speech_engine.transcribe_source_audio(concat, dur, language_override="auto")
    return {
        "duration_s": dur,
        "detected_languages": res.language_metadata.detected_languages,
        "is_mixed_language": res.language_metadata.is_mixed_language,
        "segment_langs": [s.detected_language for s in res.segments],
    }


def main() -> None:
    clips = load_5lang_clips()
    cpu_sampler = CpuWindowSampler()
    threads = benchmark_threads(clips)
    beams = benchmark_beams(clips)
    pipelines = benchmark_pipelines(clips)
    mixed = asyncio.run(test_mixed_language_segmentation(clips))
    rss, peak = get_process_memory_mb()

    report = {
        "threads_benchmark": threads,
        "beams_benchmark": beams,
        "pipelines_benchmark": pipelines,
        "mixed_language_segmentation": mixed,
        "rss_mb": rss,
        "peak_ram_mb": peak,
        "cpu_pct": cpu_sampler.sample_percent(),
    }
    out = BACKEND_DIR / "benchmark_phase2_results.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out}")
    print("Threads:", threads)
    print("Beams:", beams)
    print("Mixed:", mixed)
    for p in pipelines:
        print(p["pipeline"], "total_ms=", p["mean_total_ms"], "rtf=", p["mean_rtf"])


if __name__ == "__main__":
    main()
