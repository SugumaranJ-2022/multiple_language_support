from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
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


def run_benchmark(models_to_run: list[str] | None = None) -> dict:
    manifest = json.loads((CORPUS_DIR / "manifest.json").read_text(encoding="utf-8"))

    decoded_clips = []
    for item in manifest:
        proc = decode_audio_file(CORPUS_DIR / item["file"], target_sample_rate=settings.SAMPLE_RATE)
        decoded_clips.append({**item, "processed": proc})

    models = models_to_run or ["tiny", "base", "small"]
    summary_runs = []

    for model_id in models:
        t_load = time.perf_counter()
        model = WhisperModel(
            model_id,
            device="cpu",
            compute_type=settings.CPU_COMPUTE_TYPE,
            cpu_threads=settings.CPU_THREADS,
            download_root=str(settings.model_cache_path),
            local_files_only=True,
        )
        load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)

        per_lang: dict[str, list[dict]] = {}
        all_rows = []
        for clip in decoded_clips:
            proc = clip["processed"]
            cpu_sampler = CpuWindowSampler()
            t0 = time.perf_counter()
            segs_gen, _ = model.transcribe(
                proc.samples,
                task="transcribe",
                language=clip["lang"],
                beam_size=1 if model_id in ("tiny", "base") else 2,
                temperature=0.0,
                vad_filter=True,
                repetition_penalty=1.10,
                no_repeat_ngram_size=3,
                condition_on_previous_text=False,
            )
            segs = list(segs_gen)
            stt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            hyp = " ".join((s.text or "").strip() for s in segs).strip()
            wer, cer = compute_wer_cer(clip["text"], hyp)
            rtf = round((stt_ms / 1000.0) / max(0.1, proc.duration_seconds), 3)
            rss_mb, peak_rss_mb = get_process_memory_mb()
            row = {
                "id": clip["id"],
                "lang": clip["lang"],
                "duration_s": round(proc.duration_seconds, 2),
                "wer_pct": wer,
                "cer_pct": cer,
                "stt_ms": stt_ms,
                "rtf": rtf,
                "cpu_percent": cpu_sampler.sample_percent(),
                "rss_mb": rss_mb,
                "peak_rss_mb": peak_rss_mb,
            }
            all_rows.append(row)
            per_lang.setdefault(clip["lang"], []).append(row)

        del model

        lang_summary = {}
        for lang, rows in per_lang.items():
            lang_summary[lang] = {
                "clips": len(rows),
                "mean_duration_s": round(sum(r["duration_s"] for r in rows) / len(rows), 2),
                "mean_wer_pct": round(sum(r["wer_pct"] for r in rows) / len(rows), 2),
                "mean_cer_pct": round(sum(r["cer_pct"] for r in rows) / len(rows), 2),
                "mean_stt_ms": round(sum(r["stt_ms"] for r in rows) / len(rows), 2),
                "mean_rtf": round(sum(r["rtf"] for r in rows) / len(rows), 3),
            }

        summary_runs.append(
            {
                "model": model_id,
                "load_ms": load_ms,
                "total_clips": len(all_rows),
                "overall_mean_wer_pct": round(sum(r["wer_pct"] for r in all_rows) / len(all_rows), 2),
                "overall_mean_cer_pct": round(sum(r["cer_pct"] for r in all_rows) / len(all_rows), 2),
                "overall_mean_stt_ms": round(sum(r["stt_ms"] for r in all_rows) / len(all_rows), 2),
                "overall_mean_rtf": round(sum(r["rtf"] for r in all_rows) / len(all_rows), 3),
                "per_language": lang_summary,
            }
        )

    out_path = BACKEND_DIR / "benchmark_wer_150_results.json"
    out_path.write_text(json.dumps({"runs": summary_runs}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"runs": summary_runs}, indent=2, ensure_ascii=False))
    return {"runs": summary_runs}


if __name__ == "__main__":
    models_arg = sys.argv[1:] if len(sys.argv) > 1 else None
    run_benchmark(models_arg)

