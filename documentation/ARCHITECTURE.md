# LinguaVoice AI — Finalized Enterprise Architecture & Dependency Plan (Phase 2)

## 1. Core Architectural Principles
- **Zero Manual Model / Language Selection**: Users never select Whisper models (`base` vs `small`) or translation target languages. Target output is strictly **English (`en` / `eng_Latn`)**.
- **Offline CPU-First Execution**: All inference runs locally using permanent INT8 CTranslate2 weights (`whisper-base-int8`, `whisper-small-int8`, `nllb-200-int8`) with optional GPU fallback.
- **Backward Compatibility**: Existing `/api/*` and `/ws/translate` endpoints remain operational alongside the new versioned `/api/v1/*` API surface.

---

## 2. Finalized Module Architecture

```text
backend/app/
  main.py                          # FastAPI app, lifespan, CORS, SPA static serving
  core/
    config.py                      # Environment-driven settings + RoutingPolicy defaults
    orchestrator.py                # [Phase 4] Multi-signal IntelligentModelOrchestrator
    logging.py                     # Correlation IDs (request_id, session_id)
    security.py                    # Upload validation, safe temp files
  api/
    v1/                            # [Phase 6] Versioned enterprise routes
      audio.py                     # POST /api/v1/audio/process, POST /api/v1/audio/transcribe
      translation.py               # POST /api/v1/translation/english
      models.py                    # GET /api/v1/models/status
      metrics.py                   # GET /api/v1/metrics
    ...                            # Existing /api/* routes preserved as adapters
  services/
    audio_processor.py             # Audio decoding + SNR, RMS, clipping, speech-ratio signals
    language_detector.py           # Language identification + confidence metadata
    routing_policy.py              # [Phase 4] Benchmark-informed configurable routing policy
    transcription_quality_service.py # [Phase 4] Independent decoding & text quality evaluator
    nllb_translation_service.py    # [Phase 5] CTranslate2 NLLB-200 (eng_Latn) + chunking
    output_validation_service.py   # [Phase 5] English validation & non-English leak prevention
    model_manager.py               # [Phase 3] Thread-safe, RAM-aware Base/Small/NLLB lifecycle
    streaming_service.py           # [Phase 7] 11-step WebSocket streaming via Orchestrator
    metrics.py                     # [Phase 8] Latency, model usage, switch rate, RAM/CPU telemetry
  utils/
    language_registry.py           # [Phase 5] Centralized Whisper <-> NLLB-200 code registry
```

---

## 3. Dependency & Runtime Plan

All required runtime packages are already satisfied by [requirements-prod.txt](file:///c:/Users/Welcome/Desktop/Multiple_Language_support/backend/requirements-prod.txt) **without adding PyTorch, Transformers, or SentencePiece**:

| Component | Package | Role |
| :--- | :--- | :--- |
| Web / API / WS | `fastapi`, `uvicorn`, `websockets`, `python-multipart` | REST `/api/v1/*` + `/ws/translate` |
| Validation / Config | `pydantic`, `pydantic-settings`, `python-dotenv` | Typed schemas & env config |
| Speech Recognition | `faster-whisper`, `ctranslate2`, `onnxruntime` | Whisper Base/Small INT8 + Silero VAD |
| Translation | `ctranslate2`, `tokenizers` | NLLB-200 Distilled INT8 (`eng_Latn`) |
| Audio Processing | `av`, `numpy` | 16 kHz mono float32 decode & signal analysis |
| Persistence / Export | `sqlalchemy`, `reportlab`, `python-docx` | SQLite history & PDF/DOCX export |

**Active Bundled Models (INT8)**:
- `whisper-base-int8` (`76.47 MB`) — Fast recognition path
- `whisper-small-int8` (`240.32 MB`) — High-accuracy recognition & fallback path
- `nllb-200-int8` (`599.65 MB` weights + `~21.15 MB` tokenizer assets) — Local English translation

---

## 4. Intelligent Model Orchestrator & Routing Policy Design

### Routing Signals
1. **Language Signals**: Detected language code, detection probability, benchmark-informed preference (`en` -> `base` [12.64% vs 17.72% WER]; `ta`/`te`/`ml`/`hi` -> `small`; unbenchmarked -> `small` unless clear + low-latency mode).
2. **Audio Signals**: Duration, SNR estimate, RMS energy, clipping flag, speech activity ratio.
3. **Recognition Signals** (post-pass): `avg_logprob`, `no_speech_prob`, word/phrase repetition loop detection, abnormal length ratio, script-language consistency.
4. **Runtime Signals**: `available_ram_mb`, loaded model cache state, active inference count, `CPU_THREADS=4`, `NLLB_THREADS=2`.

### Bounded Retry Policy
- `MAX_RECOGNITION_ATTEMPTS = 2` (configurable).
- Do **not** retry if `is_silent` / `no_speech` is confirmed.
- If initial model (`base` or `small`) fails quality threshold (e.g., empty text, repetition loop, low logprob with speech present, or script mismatch), switch to the alternative Whisper model, compare `TranscriptionQualityAssessment`, select the higher-quality valid transcript, and record the switching event + explanation.

---

## 5. Versioned `/api/v1/*` Contracts

- `POST /api/v1/audio/process`: Accepts audio file -> runs full Orchestrator -> NLLB -> English validation -> returns `{ english_text, detected_language, language_confidence, selected_model, model_selection_reason, retry_triggered, quality_assessment, translation_status, total_duration_ms, correlation_id }`.
- `POST /api/v1/audio/transcribe`: Internal/diagnostic transcription + routing signals without translation.
- `POST /api/v1/translation/english`: Translates text to `eng_Latn` via NLLB-200 (with English bypass).
- `GET /api/v1/models/status`: Returns Base, Small, and NLLB readiness, loaded/active status, and RAM footprint.
- `GET /api/v1/metrics`: Returns average transcription/translation/total latency, model usage & switch frequencies, RAM/CPU, and request success/failure counts.

---

## 6. 11-Step Frontend Lifecycle States
`Audio received` -> `Audio preprocessing` -> `Detecting language` -> `Evaluating audio` -> `Selecting Whisper model` -> `Transcribing speech` -> `Evaluating recognition quality` -> `Retrying with alternative model` *(when triggered)* -> `Translating through NLLB` -> `Validating English output` -> `Completed`.
