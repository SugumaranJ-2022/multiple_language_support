# System Architecture

## 1. Layered Architecture Overview

LinguaVoice AI follows a modular 12-layer architecture separating presentation, API communication, audio acquisition, audio decoding/normalization, speech recognition, language metadata detection, English validation, text post-processing, real-time streaming, persistence, security, and testing.

```mermaid
flowchart TD
    U["User Voice (Microphone / Audio File)"] --> A["Audio Capture (AudioWorklet / MediaRecorder / Upload)"]
    A --> B["Transport Layer (WebSocket /ws/translate or REST /api/upload)"]
    B --> C["Audio Processor (PyAV Decode, Mono 16kHz Resample, Silence & Clipping Check)"]
    C --> D["Silero VAD & Speech Segmentation"]
    D --> E["Faster-Whisper Multilingual Engine (task='translate', multilingual=True)"]
    E --> F["Language Metadata & Mixed-Language Detector"]
    F --> G["English Output Validator (Script, Romanization & Hallucination Check)"]
    G --> H["Text Post-Processor (Capitalization, Punctuation, Overlap Deduplication)"]
    H --> I["Real-Time Display & Editable Transcript UI"]
    I --> J["SQLite Persistence & Multi-Format Export (TXT, JSON, SRT, VTT, PDF, DOCX)"]
```

## 2. Data Flow Diagram — Level 0

```mermaid
flowchart LR
    User(["User"]) -->|Voice Audio / File| System["LinguaVoice AI System"]
    System -->|Validated English Text & Exports| User
```

## 3. Data Flow Diagram — Level 1

```mermaid
flowchart TD
    User(["User"]) -->|1. Live PCM / Audio File| P1["1.0 Audio Acquisition & Validation"]
    P1 -->|2. Normalized 16kHz Float32| P2["2.0 Multilingual AI Translation (Faster-Whisper)"]
    P2 -->|3. Raw Segments + Lang Info| P3["3.0 English Validation & Post-Processing"]
    P3 -->|4. Validated English Text| User
    P3 -->|5. Optional Save| DB[("SQLite DB")]
    DB -->|6. Saved Sessions| P4["4.0 History & Export Service"]
    P4 -->|7. TXT/JSON/SRT/VTT/PDF/DOCX| User
```

## 4. Component Diagram

```mermaid
flowchart LR
    subgraph Frontend ["Frontend (React + TypeScript + Vite)"]
        UI["Pages (Dashboard, Upload, History, Settings, About)"]
        Mic["useMicrophone + AudioWorklet"]
        WSClient["useWebSocketTranslation"]
        ApiClient["Axios REST Client"]
        UI --> Mic
        UI --> WSClient
        UI --> ApiClient
    end

    subgraph Backend ["Backend (FastAPI + Python)"]
        REST["REST Routers (/api/*)"]
        WSEndpoint["WebSocket Router (/ws/translate)"]
        StreamSvc["StreamingSession"]
        SpeechEng["SpeechEngine + ModelManager"]
        AudioProc["AudioProcessor (PyAV)"]
        Validator["EnglishValidator + TextProcessor"]
        Repo["Repositories (SQLAlchemy)"]
        ExportSvc["ExportService"]
        DB[("SQLite")]

        ApiClient --> REST
        WSClient --> WSEndpoint
        WSEndpoint --> StreamSvc
        StreamSvc --> SpeechEng
        REST --> AudioProc
        REST --> SpeechEng
        SpeechEng --> Validator
        REST --> Repo
        Repo --> DB
        REST --> ExportSvc
    end
```

## 5. Class Diagram (Backend Core)

```mermaid
classDiagram
    class ModelManager {
        -WhisperModel _model
        -str _model_name
        -str _state
        +ensure_loaded(model_name, preferred_device)
        +switch_model(model_name, preferred_device)
        +get_status() ModelStatusInfo
        +unload()
    }
    class SpeechEngine {
        +translate_audio(samples, duration_seconds, is_silent) SpeechTranslationResult
        -_run_inference_sync(...)
        -_retry_segment_translation(...)
    }
    class StreamingSession {
        +str session_id
        +str state
        +bytearray pcm_buffer
        +str finalized_text
        +append_pcm(data)
        +has_window_ready() bool
        +process_next_window(is_final_flush) dict
    }
    class TranslationSession {
        +str id
        +str title
        +str original_english_text
        +str edited_english_text
        +str output_language
        +list~TranslationSegment~ segments
    }
    SpeechEngine --> ModelManager : uses
    StreamingSession --> SpeechEngine : calls
    TranslationSession "1" --> "*" TranslationSegment : contains
```
