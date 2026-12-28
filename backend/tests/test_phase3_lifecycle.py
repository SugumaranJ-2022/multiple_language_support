from __future__ import annotations

from app.core.config import settings
from app.services.model_manager import model_manager


def test_model_lifecycle_ref_guard_and_eviction() -> None:
    prev_strategy = settings.MODEL_LOADING_STRATEGY
    try:
        # Load Whisper Base INT8 and Whisper Small INT8 via lifecycle manager
        base_model, base_ms = model_manager.get_whisper_model_sync("base")
        small_model, small_ms = model_manager.get_whisper_model_sync("small")
        assert base_model is not None
        assert small_model is not None
        assert base_ms >= 0.0
        assert small_ms >= 0.0

        statuses = model_manager.get_all_model_statuses()
        assert statuses["models"]["whisper_base_int8"]["loaded"] is True
        assert statuses["models"]["whisper_small_int8"]["loaded"] is True
        assert "base" in statuses["loaded_models"]
        assert "small" in statuses["loaded_models"]

        # Active request guard: cannot unload while use_model("base") is active
        with model_manager.use_model("base"):
            assert model_manager.get_all_model_statuses()["models"]["whisper_base_int8"]["active_requests"] == 1
            assert model_manager.unload_model("base") is False

        # Once released, on_demand eviction removes unused models except keep={"small"}
        settings.MODEL_LOADING_STRATEGY = "on_demand"
        evicted = model_manager.evict_unused_models(keep={"small"})
        assert "base" in evicted
        assert "small" not in evicted
        assert model_manager.get_all_model_statuses()["models"]["whisper_base_int8"]["loaded"] is False
    finally:
        settings.MODEL_LOADING_STRATEGY = prev_strategy
