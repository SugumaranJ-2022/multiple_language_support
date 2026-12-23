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
from app.core.config import settings
from app.main import app
from app.services.fallback_translator import fallback_translator
from app.services.metrics import CpuWindowSampler, get_process_memory_mb
from app.services.model_manager import model_manager
from benchmarks.benchmark_phase6_2 import run_matched_ws


def main() -> None:
    settings.ENABLE_AUTO_MODEL_ROUTING = True
    out_rows = []
    with TestClient(app) as client:
        client.get("/api/health")
        fallback_translator._ensure_loaded()
        # Pre-warm both routed models once (as Auto Mode keeps them persistent)
        t_route0 = time.perf_counter()
        model_manager.get_routed_model_sync("en")
        model_manager.get_routed_model_sync("ta")
        preload_ms = round((time.perf_counter() - t_route0) * 1000.0, 2)

        t_sw = time.perf_counter()
        model_manager.get_routed_model_sync("en")
        warm_route_ms = round((time.perf_counter() - t_sw) * 1000.0, 3)

        for lang in ("en", "ta", "hi", "te", "ml"):
            cpu = CpuWindowSampler()
            r = run_matched_ws(client, f"{lang}_01.mp3")
            rss, peak = get_process_memory_mb()
            r["lang"] = lang
            r["rss_mb"] = rss
            r["peak_ram_mb"] = peak
            r["cpu_pct"] = cpu.sample_percent()
            out_rows.append(r)
            print(
                f"[Auto {lang}_01] segs={r['segments_count']} partial={r['first_partial_ms']}ms "
                f"last_xlate={r['last_seg_xlate_ms']}ms gaps={r['gap_count']} text={r['english_text'][:60]!r}",
                flush=True,
            )

    report = {
        "auto_mode_preload_ms": preload_ms,
        "warm_routing_overhead_ms": warm_route_ms,
        "runs_5lang": out_rows,
    }
    out_path = BACKEND_DIR / "benchmark_phase7_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
