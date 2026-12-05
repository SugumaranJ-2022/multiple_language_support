# Test Plan

## Scope
1. **Backend Unit & API Integration Tests (`pytest`)**: Health, languages, model catalog, settings CRUD, history CRUD, 6-format export, security helpers, English output validation, text normalization/deduplication, PyAV/PCM16 audio processing, invalid upload rejection.
2. **Frontend Component Tests (`vitest` + React Testing Library)**: Dashboard rendering, auto-detect & English-only badges, recording controls.
3. **Multilingual & Code-Switching Evaluation (`evaluation/evaluate_multilingual.py`)**: End-to-end Faster-Whisper `small` evaluation on actual spoken audio across English, Tamil, Telugu, Malayalam, Hindi, mixed-language combinations, and silence.
4. **Offline Mode Verification**: Loading cached Whisper `small` with `MODEL_OFFLINE_MODE=true`.
