# LinguaVoice AI

**Speak in any supported language. Understand in English.**

LinguaVoice AI is a local-first, privacy-focused, real-time multilingual speech recognition and semantic English translation web application. Users can speak naturally in **English (`en`), Tamil (`ta`), Telugu (`te`), Malayalam (`ml`), Hindi (`hi`)**, or switch between them mid-sentence and mid-conversation without manual language selection—viewing **Live Transcription** in the original script alongside **English Translation** simultaneously.

---

## Key Features

### 1. Real-Time Dual-Panel Translator & Display Modes
- **Live Transcription Panel (Left)**: Displays spoken words in their original script (Tamil, Telugu, Malayalam, Devanagari, English) immediately as preliminary and finalized text.
- **English Translation Panel (Right)**: Translates recognized speech into semantic English continuously without requiring you to press Stop first.
- **3 Switchable Display Modes**: `Dual Panel` (default), `Transcription Only`, and `Translation Only`—switchable at any time without losing text or interrupting an active recording.

### 2. Continuous & Long-Sentence Speech Recognition
- **Adaptive Speech Segmentation**: Scans for natural silence endpoints (`1200 ms` default) after `3.0 s` minimum, or cuts continuous speech at the lowest-energy frame up to `25.0 s` while retaining `2.0 s` of overlap context.
- **Slow & Quiet Speech Support**: Tuned Silero VAD (`threshold=0.30`, `min_speech_duration_ms=100`), relaxed `no_speech_threshold` (`0.80`), peak-aware silence detection, and up to `10x` gentle gain normalization for soft or slow speech with pauses.
- **Non-Blocking Dual-Queue Streaming (`/ws/translate`)**: Dedicated background transcription and translation workers keep WebSocket audio reception non-blocking.
- **Memory-Bounded Buffering & Disk Spooling**: Keeps up to 2 minutes of unprocessed PCM16 in RAM and automatically spools overflow to temporary `.pcm` files for 60+ minute sessions, with sequence-number gap detection and full buffer draining on **Stop**.
- **Stateful AudioWorklet Capture**: Anti-aliased linear-interpolated resampling from browser sample rate to `16,000 Hz` mono PCM16 (`0x4C56` framed packets), `AudioContext` suspension recovery, clipping detection, and `MediaRecorder` fallback.

### 3. 100% Local AI Engine (No Paid API Keys)
- **Primary Engine**: **Faster-Whisper** (`Systran/faster-whisper-*`, `CTranslate2` INT8 on CPU, Float16 on CUDA GPU with automatic CPU fallback) supporting `base` (Fast), `small` (Balanced default), `medium` (High Accuracy), and `large-v3` (Maximum Accuracy).
- **Secondary Fallback**: Local **NLLB-200** (`facebook/nllb-200-distilled-600M`) lazy-loaded for Indic-to-English fallback (`tam_Taml`, `tel_Telu`, `mal_Mlym`, `hin_Deva` → `eng_Latn`).
- **Context-Aware Validation**: Multi-signal English output validator (Unicode script check, Romanized Indic checks, abnormal repetition & hallucination filtering) and Silero VAD with automatic retry on probable speech.
- **Offline Ready**: Works completely offline once models are cached in `./models/` (`MODEL_OFFLINE_MODE=true`).

### 4. Privacy-First History, Settings & Unicode Exports
- **SQLite Persistence**: `save_history=false` and `save_audio=false` by default; users can save sessions manually or enable auto-save in **Settings**.
- **Search, Edit & Multi-Format Export**: Search/filter saved sessions, edit both original transcription and English translation independently, and export **Original Only**, **English Only**, or **Both** as `TXT`, `JSON`, `SRT`, `VTT`, `PDF` (with embedded Unicode TTF fonts for Indic scripts), and `DOCX`.
- **Advanced Settings**: Model presets, CPU/CUDA selector, microphone sensitivity gain, echo cancellation, noise suppression, Silero VAD threshold, silence endpoint duration, streaming window/overlap, NLLB-200 fallback toggle, Light/Dark/System themes, and an interactive **Test Microphone** tool.

---

## Project Structure

```text
Multiple_Language_support/
├── backend/
│   ├── app/
│   │   ├── api/            # REST endpoints (health, models, translation, history, settings) & WebSocket (/ws/translate)
│   │   ├── core/           # Configuration, structured logging, security & temp file helpers
│   │   ├── database/       # SQLAlchemy engine, session, safe SQLite column migrations
│   │   ├── models/         # ORM models (TranslationSession, TranslationSegment, ApplicationSettings)
│   │   ├── repositories/   # History & settings CRUD repositories
│   │   ├── schemas/        # Pydantic v2 request/response schemas
│   │   └── services/       # ModelManager, SpeechEngine, StreamingSession, AudioProcessor, FallbackTranslator, Validator, ExportService
│   ├── tests/              # Pytest unit & integration tests
│   ├── requirements.txt
│   └── requirements-dev.txt
├── frontend/
│   ├── public/             # pcm-processor.js AudioWorklet, favicon.svg, favicon.ico
│   ├── src/
│   │   ├── components/     # AudioRecorder, AudioWaveform, TranscriptionPanel, TranslationOutput, LanguageDisplay, ModelStatus, Layout
│   │   ├── context/        # ThemeContext (light/dark/system)
│   │   ├── hooks/          # useMicrophone, useWebSocket
│   │   ├── pages/          # Dashboard, LiveTranslator, History, Settings, About
│   │   ├── services/       # Axios REST API client
│   │   ├── tests/          # Vitest + React Testing Library tests
│   │   └── types/          # TypeScript interfaces
│   └── package.json
├── models/                 # Local Faster-Whisper & NLLB-200 model cache
├── data/                   # Local SQLite database (linguavoice.db)
├── evaluation/             # Multilingual evaluation scripts & results
├── scripts/                # Automated setup scripts (setup.ps1, setup.sh)
├── documentation/          # Architecture, API, SRS, evaluation & test reports
├── .env.example
├── .gitignore
├── LICENSE
├── THIRD_PARTY_NOTICES.md
└── README.md
```

---

## Installation & Setup

### Option 1: Automated Setup
- **Windows PowerShell**:
  ```powershell
  .\scripts\setup.ps1
  ```
- **Linux / macOS**:
  ```bash
  bash scripts/setup.sh
  ```

### Option 2: Manual Setup
1. Copy `.env.example` to `.env` (no API keys required).
2. **Backend**:
   ```powershell
   python -m venv backend\.venv
   .\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -r backend\requirements-dev.txt
   ```
   *(Optional local NLLB-200 fallback dependencies: `pip install torch transformers sentencepiece`)*
3. **Frontend**:
   ```powershell
   cd frontend
   npm install
   ```

---

## Running the Application

1. **Start Backend** (Terminal 1):
   ```powershell
   cd backend
   .\.venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000
   ```
2. **Start Frontend** (Terminal 2):
   ```powershell
   cd frontend
   npm run dev
   ```
3. Open **http://localhost:5173** in your browser.  
   Interactive OpenAPI/Swagger documentation is available at **http://127.0.0.1:8000/docs**.

---

## Running Tests & Linting

- **Backend Linter & Tests**:
  ```powershell
  .\backend\.venv\Scripts\ruff.exe check backend\app backend\tests
  cd backend; .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Frontend Build & Tests**:
  ```powershell
  cd frontend
  npm run build
  npm test
  ```

---

## License & Notices
Licensed under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for open-source library and AI model attributions.
