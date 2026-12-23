from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np


@dataclass
class EngineSegment:
    segment_index: int
    start_time: float
    end_time: float
    text: str
    detected_language: str
    language_probability: float | None = None
    avg_logprob: float | None = None


@dataclass
class EngineTranscriptionResult:
    text: str
    segments: list[EngineSegment] = field(default_factory=list)
    detected_language: str = "en"
    language_probability: float | None = None
    duration_seconds: float = 0.0
    processing_time_ms: float = 0.0
    engine_name: str = ""
    model_name: str = ""


class BaseSTTEngine(ABC):
    """Unified interface for Speech-to-Text and direct speech-to-English engines."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the engine's runtime dependencies are installed."""

    @abstractmethod
    def load(self, model_path_or_id: str, **kwargs) -> float:
        """Load the model into memory and return load time in ms."""

    @abstractmethod
    def unload(self) -> None:
        """Release model resources from memory."""

    @abstractmethod
    def transcribe(
        self,
        samples: np.ndarray,
        task: str = "transcribe",
        language: str | None = None,
        beam_size: int = 1,
        temperature: float = 0.0,
        **kwargs,
    ) -> EngineTranscriptionResult:
        """Run synchronous transcription or direct translation on 16 kHz float32 PCM."""
