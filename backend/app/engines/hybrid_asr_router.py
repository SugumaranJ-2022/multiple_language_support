from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from app.core.config import settings
from app.services.model_manager import model_manager


@dataclass
class ASRRouteDecision:
    language: str
    engine: str
    model_id: str
    is_experimental: bool = False
    reason: str = ""


class HybridASRRouter:
    """Modular per-language ASR router with experimental Indic hooks disabled by default."""

    def __init__(self) -> None:
        self._experimental_engines: dict[str, Callable] = {}
        self.experimental_enabled: bool = False

    def register_experimental_engine(self, lang_code: str, loader_fn: Callable) -> None:
        self._experimental_engines[lang_code] = loader_fn

    def resolve_route(self, detected_lang: str | None) -> ASRRouteDecision:
        lang = (detected_lang or "unknown").split("-")[0].lower()
        if (
            self.experimental_enabled
            and lang in ("te", "ml")
            and lang in self._experimental_engines
        ):
            return ASRRouteDecision(
                language=lang,
                engine="experimental_indic_asr",
                model_id=f"experimental-{lang}",
                is_experimental=True,
                reason=f"Experimental native ASR enabled for '{lang}'.",
            )

        if lang == "en" and settings.ENABLE_AUTO_MODEL_ROUTING:
            return ASRRouteDecision(
                language="en",
                engine="faster_whisper",
                model_id="base",
                is_experimental=False,
                reason="English routed to fast Whisper Base INT8.",
            )

        if lang in ("ta", "hi", "te", "ml"):
            return ASRRouteDecision(
                language=lang,
                engine=model_manager.active_engine,
                model_id="small" if model_manager.active_engine == "faster_whisper" else model_manager.get_status().model_name,
                is_experimental=False,
                reason=f"Indic language '{lang}' routed to verified Whisper Small INT8.",
            )

        return ASRRouteDecision(
            language=lang,
            engine=model_manager.active_engine,
            model_id=model_manager.get_status().model_name,
            is_experimental=False,
            reason="Fallback to active Whisper Small INT8.",
        )


hybrid_asr_router = HybridASRRouter()
