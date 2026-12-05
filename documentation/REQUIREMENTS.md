# Functional & Non-Functional Requirements

## Functional Requirements
- **FR-1**: Accept live microphone input via Web Audio API / `AudioWorklet` (16 kHz mono PCM16) and `MediaRecorder`.
- **FR-2**: Accept uploaded audio files (`.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, `.flac`, `.aac`) up to configurable size/duration limits.
- **FR-3**: Automatically detect spoken language across English, Tamil, Telugu, Malayalam, Hindi, and mixed-language speech without mandatory manual selection.
- **FR-4**: Perform semantic speech-to-English translation (`task="translate"`, `multilingual=True`), never outputting non-English scripts or untranslated transliteration as finalized text.
- **FR-5**: Stream near-real-time preliminary and finalized English text over WebSocket (`/ws/translate`) with overlap deduplication and final buffer flushing.
- **FR-6**: Provide an editable English transcript workspace with copy, clear, word/character count, SQLite history (disabled by default), and export (TXT, JSON, SRT, VTT, PDF, DOCX).

## Non-Functional Requirements
- **NFR-1 (Hardware)**: Run on standard CPU laptops (8 GB RAM) using INT8 quantization, with optional CUDA GPU acceleration and automatic CPU fallback.
- **NFR-2 (Privacy)**: No recording without permission, no permanent raw audio storage by default, no transcript logging by default, temporary file cleanup in `finally` blocks.
- **NFR-3 (Security)**: Filename sanitization, path traversal prevention, MIME/extension validation, bounded streaming buffers, CORS & WebSocket origin validation, and safe error responses without stack traces.
- **NFR-4 (Offline)**: Operate locally once model weights are cached in `./models`.
