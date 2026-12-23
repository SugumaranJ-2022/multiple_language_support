from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

os.environ["APP_ENV"] = "test"
os.environ["SAVE_HISTORY"] = "false"

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.engines.whisper_cpp_engine import WHISPER_CPP_CATALOG, WhisperCppEngine
from app.main import app
from app.optimization.hardware_detector import detect_hardware
from app.optimization.model_inspector import inspect_installed_models
from app.services.model_manager import PERFORMANCE_PROFILES, model_manager


def test_hardware_and_storage_inspection() -> None:
    hw = detect_hardware()
    assert hw.logical_cores >= 1
    assert hw.physical_cores >= 1
    assert hw.recommended_cpu_threads >= 1
    assert isinstance(hw.supported_cpu_compute_types, list)

    storage = inspect_installed_models()
    assert "installed_models" in storage
    assert "total_models_dir_mb" in storage
    assert storage["total_models_dir_mb"] >= 0.0


def test_whisper_cpp_catalog_and_missing_file_handling() -> None:
    assert "tiny-q5_1" in WHISPER_CPP_CATALOG
    assert "base-q5_1" in WHISPER_CPP_CATALOG
    assert "small-q5_1" in WHISPER_CPP_CATALOG

    engine = WhisperCppEngine()
    assert engine.resolve_ggml_path("nonexistent-ggml-model-xyz") is None


def test_models_api_exposes_profiles_and_hardware() -> None:
    model_manager._lock = asyncio.Lock()
    model_manager._inference_semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_INFERENCE)
    with TestClient(app) as client:
        res_models = client.get("/api/models")
        assert res_models.status_code == 200
        data = res_models.json()
        assert "profiles" in data
        assert len(data["profiles"]) == len(PERFORMANCE_PROFILES)
        assert "storage" in data

        res_hw = client.get("/api/model/hardware")
        assert res_hw.status_code == 200
        hw_data = res_hw.json()
        assert "logical_cores" in hw_data
        assert "recommended_cpu_threads" in hw_data
