# Audio Processing Pipeline

Implemented in `backend/app/services/audio_processor.py` using PyAV (`av`) and NumPy:

1. **Format Support**: `.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, `.flac`, `.aac`.
2. **Decoding & Resampling**: PyAV decodes the first audio stream and resamples via `AudioResampler(format="fltp", layout="mono", rate=16000)`.
3. **PCM16 Streaming Conversion**: `decode_pcm16_bytes` converts signed 16-bit little-endian mono PCM frames from `/ws/translate` into normalized `float32` samples in `[-1.0, 1.0]`.
4. **Validation & Quality Checks**:
   - Rejects empty/missing files, zero-sample streams, and recordings under 0.05s or over `MAX_AUDIO_DURATION_SECONDS`.
   - Computes RMS and peak levels; flags silent audio (`rms < 0.0025` or `peak < 0.01`) to prevent Whisper hallucinations.
   - Detects clipping (`>= 2%` samples at `>= 0.99`).
   - Applies gentle gain normalization only to quiet non-silent speech (`0.01 < peak < 0.25`, max 6x gain).
