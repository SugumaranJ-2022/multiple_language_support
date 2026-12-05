from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import av
import numpy as np

from app.core.config import settings


class AudioProcessingError(Exception):
    """Raised when audio cannot be decoded or fails validation."""


@dataclass
class ProcessedAudio:
    samples: np.ndarray
    sample_rate: int
    duration_seconds: float
    rms_level: float
    peak_level: float
    is_silent: bool
    is_clipped: bool


def decode_audio_file(
    file_path: Path | str,
    target_sample_rate: int = settings.SAMPLE_RATE,
    max_duration_seconds: int = settings.MAX_AUDIO_DURATION_SECONDS,
) -> ProcessedAudio:
    """Decode an audio file with PyAV into mono 16 kHz float32 PCM and validate it."""
    path = Path(file_path)
    if not path.exists() or path.stat().st_size == 0:
        raise AudioProcessingError("The audio file is empty or missing.")

    chunks: list[np.ndarray] = []
    try:
        with av.open(str(path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise AudioProcessingError("No audio stream was found in the file.")

            resampler = av.audio.resampler.AudioResampler(
                format="fltp",
                layout="mono",
                rate=target_sample_rate,
            )

            for frame in container.decode(audio=0):
                resampled_frames = resampler.resample(frame)
                for resampled in resampled_frames:
                    arr = resampled.to_ndarray()
                    if arr.ndim == 2:
                        arr = arr[0]
                    chunks.append(arr.astype(np.float32, copy=False))

            # Flush resampler
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32, copy=False))
    except AudioProcessingError:
        raise
    except Exception as exc:
        raise AudioProcessingError("The audio could not be decoded. It may be corrupted or unsupported.") from exc

    if not chunks:
        raise AudioProcessingError("No decodable audio samples were found in the file.")

    samples = np.concatenate(chunks)
    if samples.size == 0:
        raise AudioProcessingError("The decoded audio contains zero samples.")

    return _analyze_and_normalize(samples, target_sample_rate, max_duration_seconds)


def decode_pcm16_bytes(
    pcm_bytes: bytes,
    sample_rate: int = settings.SAMPLE_RATE,
    max_duration_seconds: int = settings.MAX_AUDIO_DURATION_SECONDS,
) -> ProcessedAudio:
    """Convert signed 16-bit little-endian mono PCM bytes into normalized float32 audio."""
    if not pcm_bytes or len(pcm_bytes) < 2:
        raise AudioProcessingError("Empty PCM audio buffer.")
    # Ensure even byte length for int16
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    pcm_int16 = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16)
    samples = (pcm_int16.astype(np.float32) / 32768.0).clip(-1.0, 1.0)
    return _analyze_and_normalize(samples, sample_rate, max_duration_seconds)


def _analyze_and_normalize(
    samples: np.ndarray,
    sample_rate: int,
    max_duration_seconds: int,
) -> ProcessedAudio:
    duration_seconds = float(samples.shape[0]) / float(sample_rate)
    if duration_seconds <= 0.05:
        raise AudioProcessingError("The audio recording is too short to contain speech.")
    if duration_seconds > max_duration_seconds:
        raise AudioProcessingError(
            f"Audio duration ({duration_seconds:.1f}s) exceeds the maximum allowed limit ({max_duration_seconds}s)."
        )

    samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    rms_level = float(np.sqrt(np.mean(np.square(samples))))
    peak_level = float(np.max(np.abs(samples)))
    # Use 'and' so slow speech with pauses between words is not misclassified as silence
    is_silent = rms_level < 0.0008 and peak_level < 0.008
    clipped_fraction = float(np.mean(np.abs(samples) >= 0.99))
    is_clipped = clipped_fraction > 0.02

    # Gentle gain normalization for quiet/slow recordings without boosting pure noise
    if not is_silent and 0.008 <= peak_level < 0.30:
        gain = min(0.7 / peak_level, 10.0)
        samples = np.clip(samples * gain, -1.0, 1.0)
        rms_level = float(np.sqrt(np.mean(np.square(samples))))
        peak_level = float(np.max(np.abs(samples)))

    return ProcessedAudio(
        samples=samples,
        sample_rate=sample_rate,
        duration_seconds=duration_seconds,
        rms_level=rms_level,
        peak_level=peak_level,
        is_silent=is_silent,
        is_clipped=is_clipped,
    )
