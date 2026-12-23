from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

os.environ["MODEL_OFFLINE_MODE"] = "true"
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from app.core.config import settings
from app.main import app
from app.services.fallback_translator import fallback_translator
from app.services.metrics import CpuWindowSampler, get_process_memory_mb
from app.services.model_manager import model_manager
from benchmarks.benchmark_phase6_2 import run_matched_ws


def main() -> None:
    random.seed(42)
    schedule = ["fast", "balanced", "auto"] * 3
    random.shuffle(schedule)
    print("Randomized execution order:", schedule, flush=True)

    runs: dict[str, list[dict]] = {"fast": [], "balanced": [], "auto": []}

    with TestClient(app) as client:
        client.get("/api/health")
        fallback_translator._ensure_loaded()
        model_manager.get_routed_model_sync("en")
        model_manager.get_routed_model_sync("ta")

        for idx, mode in enumerate(schedule, start=1):
            if mode == "fast":
                settings.ENABLE_AUTO_MODEL_ROUTING = False
                client.post("/api/model/load", json={"model_name": "base", "preferred_device": "cpu"})
            elif mode == "balanced":
                settings.ENABLE_AUTO_MODEL_ROUTING = False
                client.post("/api/model/load", json={"model_name": "small", "preferred_device": "cpu"})
            else:
                settings.ENABLE_AUTO_MODEL_ROUTING = True

            cpu = CpuWindowSampler()
            r_en = run_matched_ws(client, "en_01.mp3")
            r_ta = run_matched_ws(client, "ta_01.mp3")
            rss, peak = get_process_memory_mb()
            cpu_pct = cpu.sample_percent()

            entry = {
                "en_partial_ms": r_en["first_partial_ms"],
                "en_final_ms": r_en["last_seg_xlate_ms"],
                "en_gaps": r_en["gap_count"],
                "ta_partial_ms": r_ta["first_partial_ms"],
                "ta_final_ms": r_ta["last_seg_xlate_ms"],
                "ta_gaps": r_ta["gap_count"],
                "rss_mb": rss,
                "peak_ram_mb": peak,
                "cpu_pct": cpu_pct,
            }
            runs[mode].append(entry)
            print(
                f"[{idx}/9 {mode}] en_final={entry['en_final_ms']}ms | ta_final={entry['ta_final_ms']}ms | cpu={cpu_pct}%",
                flush=True,
            )

    summary = {}
    for mode, items in runs.items():
        summary[mode] = {
            "en_partial_median_ms": round(statistics.median(x["en_partial_ms"] for x in items if x["en_partial_ms"]), 2),
            "en_final_median_ms": round(statistics.median(x["en_final_ms"] for x in items), 2),
            "en_final_max_ms": max(x["en_final_ms"] for x in items),
            "ta_partial_median_ms": round(statistics.median(x["ta_partial_ms"] for x in items if x["ta_partial_ms"]), 2),
            "ta_final_median_ms": round(statistics.median(x["ta_final_ms"] for x in items), 2),
            "ta_final_max_ms": max(x["ta_final_ms"] for x in items),
            "peak_ram_mb": max(x["peak_ram_mb"] for x in items),
            "cpu_median_pct": round(statistics.median(x["cpu_pct"] for x in items), 1),
            "dropped_frames": sum(x["en_gaps"] + x["ta_gaps"] for x in items),
        }

    out = BACKEND_DIR / "benchmark_phase7_2_results.json"
    out.write_text(json.dumps({"order": schedule, "runs": runs, "summary": summary}, indent=2), encoding="utf-8")
    print("Summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
