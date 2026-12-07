# LinguaVoice AI

**Real-Time Multilingual Speech Recognition, Bidirectional Conversation Interpreter, and Speech-to-Speech Translator.**

LinguaVoice AI is a local-first, privacy-focused real-time speech-to-text, bidirectional translation, and optional speech-to-speech web application supporting **6 languages** (**English `en`**, **Tamil `ta`**, **Telugu `te`**, **Malayalam `ml`**, **Kannada `kn`**, and **Hindi `hi`**) across **all 30 directed language pairs**.

---

## Key Features

### 1. Two-Person Conversation Mode (`/conversation`) & Live Translator (`/live`)
- **Live Translator (`/live`)**: Dual-panel interface displaying **Live Transcription** (original script, left) and **English Translation** (right) simultaneously as you speak, with switchable `Dual Panel`, `Transcription Only`, and `Translation Only` modes.
- **Two-Person Conversation Mode (`/conversation`)**:
  - Configurable **Person A** and **Person B** languages across all 30 directed pairs (`EN`, `TA`, `TE`, `ML`, `KN`, `HI`).
  - **Manual Turn-Taking** (`Person A` / `Person B` active turn buttons) and **Auto (Language-Assisted)** speaker detection.
  - Ordered conversation chat history with speaker tags, quality confidence badges (`high` / `medium` / `low`), per-turn latency, **Reset Conversation**, **Save**, and **TXT Export**.
- **Optional Speech-to-Speech (TTS)**: Browser/OS `speechSynthesis` playback queue with voice selection, rate (`0.7x–1.5x`), volume control, manual replay, playback cancellation, and automatic microphone **echo gating** during voice output.

### 2. Dual Speech Recognition Modes
- **Local Offline Mode (Default)**:
  - 100% local and offline using **Faster-Whisper** (`CTranslate2` INT8 on CPU, Float16 on CUDA GPU if available) with automatic language detection (`en`, `ta`, `te`, `ml`, `hi`) and mixed-language support.
  - **Performance Profiles**: `Fast` (`base`), `Balanced` (`small`, default), and `Accuracy` (`medium` / `large-v3`).
- **Instant Browser Mic (Online, Optional)**:
  - Uses browser `SpeechRecognition` / `webkitSpeechRecognition` (`continuous=true`, `interimResults=true`) for rapid interim words in supported browsers (Chrome/Edge) with explicit source-language selection (`en`, `ta`, `te`, `kn`, `ml`, `hi`) and a mandatory privacy consent warning before enabling.
  - Includes automatic reconnection, `AbortController` + `request_seq` stale-response cancellation, and one-click fallback to **Local Offline Mode** on network or browser errors.

### 3. Bidirectional 30-Pair Translation Engine & Quality Validation
- **Indic → English (Primary)**: **AI4Bharat IndicTrans2** (`ai4bharat/indictrans2-indic-en-dist-200M`) with `indic-nlp-library` normalization, Devanagari script transliteration, and sentence-batched generation.
- **English → Indic & Direct Indic ↔ Indic (25 Pairs + Fallback)**: **Meta NLLB-200** (`facebook/nllb-200-distilled-600M`, `num_beams=1`) with direct language-to-language routing (`eng_Latn`, `tam_Taml`, `tel_Telu`, `mal_Mlym`, `kan_Knda`, `hin_Deva`) and automatic Whisper `task="translate"` fallback when script mismatch occurs.
- **Context-Aware Memory & Quality Checks**:
  - Bounded per-session `ConversationMemoryStore` for speaker/language continuity without answering queries as a third participant.
  - `quality_validator` checks target script presence, untranslated text, number preservation, and abnormal repetition.

### 4. Continuous Streaming Audio & Exports
- **Stateful AudioWorklet Capture**: Anti-aliased resampling to `16,000 Hz` mono PCM16 in `200 ms` (`3200`-sample) `0x4C56`-framed packets with sequence tracking, `AudioContext` recovery, and `MediaRecorder` fallback.
- **Memory-Bounded Buffering & Disk Spooling**: Keeps up to `2 minutes` (`3.84 MB`) of unprocessed PCM16 in RAM, spills overflow to temporary `.pcm` files for extended sessions, and drains remaining audio down to `0.1 s` on **Stop**.
- **History & Multi-Format Export**: SQLite persistence (`data/linguavoice.db`, disabled by default for privacy) with search, inline editing, and `TXT`, `JSON`, `SRT`, `VTT`, `PDF`, and `DOCX` exports.

---

## How It Works (Architecture & Data Flow)

```text
Browser Mic
 ├── Local Offline Mode:
 │     AudioWorklet (16 kHz mono PCM16, 200ms 0x4C56 frames)
 │       ──▶ WebSocket (/ws/translate)
 │             ├── Worker 1 (Transcription): Silero VAD + Faster-Whisper INT8 (beam=1 partial / beam=2 final)
 │             │     ──▶ Left Panel (transcription_partial / transcription_final)
 │             └── Worker 2 (Translation, async): IndicTrans2 (Indic→EN) / NLLB-200 (EN→Indic, Indic↔Indic)
 │                   ──▶ Right Panel / Conversation Turn (translation_partial / translation_final)
 │
 └── Instant Browser Mic (Online):
       Web Speech API (interim & final text)
         ──▶ Debounced (350ms) / Queued POST /api/translate/text
               ──▶ Local IndicTrans2 / NLLB-200 + Quality Validator + Conversation Memory
                     ──▶ Right Panel / Conversation Turn (+ optional TTS with mic echo-gating)
```

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, React Router, Lucide Icons, Web Audio `AudioWorklet`, Web Speech API (`SpeechRecognition` & `speechSynthesis`) |
| **Backend** | Python 3.14, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy (SQLite), PyAV (`av`) |
| **Speech Recognition** | `faster-whisper`, `ctranslate2` (INT8 CPU / Float16 CUDA), Silero VAD |
| **Translation** | `ai4bharat/indictrans2-indic-en-dist-200M` (`transformers`, `torch`, `indic-nlp-library`, `sacremoses`), `facebook/nllb-200-distilled-600M` (`sentencepiece`) |
| **Exports & Testing** | `reportlab`, `python-docx`, `pytest`, `ruff`, `vitest`, `@testing-library/react` |

---

## Project Structure

```text
Multiple_Language_support/
├── backend/
│   ├── app/
│   │   ├── api/            # REST endpoints (health, models, translation, history, settings) & WebSocket (/ws/translate)
│   │   ├── core/           # Settings (config.py), structured logging, security & temp file helpers
│   │   ├── database/       # SQLAlchemy engine & SQLite session
│   │   ├── models/         # ORM models (TranslationSession, TranslationSegment, ApplicationSettings)
│   │   ├── repositories/   # History & settings CRUD repositories
│   │   ├── schemas/        # Pydantic v2 request/response schemas
│   │   └── services/       # ModelManager, SpeechEngine, StreamingSession, AudioProcessor, FallbackTranslator, QualityValidator, ConversationMemory, ExportService
│   ├── tests/              # Pytest unit & integration tests
│   ├── requirements.txt
│   └── requirements-dev.txt
├── frontend/
│   ├── public/             # pcm-processor.js AudioWorklet, favicon
│   ├── src/
│   │   ├── components/     # AudioRecorder, AudioWaveform, TranscriptionPanel, TranslationOutput, LanguageDisplay, ModelStatus, Layout
│   │   ├── context/        # ThemeContext (light/dark/system)
│   │   ├── hooks/          # useMicrophone, useWebSocket, useBrowserSpeech, useSpeechSynthesis
│   │   ├── pages/          # LiveTranslator, ConversationMode, History, Settings
│   │   ├── services/       # Axios REST API client
│   │   ├── tests/          # Vitest + React Testing Library tests
│   │   └── types/          # TypeScript interfaces
│   └── package.json
├── models/                 # Local Faster-Whisper, IndicTrans2 & NLLB-200 model cache
├── data/                   # Local SQLite database (linguavoice.db)
├── scripts/                # Setup scripts (setup.ps1, setup.sh)
├── .env.example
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
1. Copy `.env.example` to `.env` (no paid API keys required).
2. **Backend**:
   ```powershell
   python -m venv backend\.venv
   .\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -r backend\requirements-dev.txt
   .\backend\.venv\Scripts\python.exe -m pip install torch transformers sentencepiece indic-nlp-library sacremoses
   ```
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
3. Open **http://localhost:5173** in your browser:
   - **Live Translator**: `/live` (default landing page)
   - **Conversation Mode**: `/conversation`
   - **History**: `/history`
   - **Settings**: `/settings`
   - **OpenAPI Docs**: http://127.0.0.1:8000/docs

---

## Running Tests & Linting

- **Backend Linter & Tests**:
  ```powershell
  .\backend\.venv\Scripts\ruff.exe check backend\app backend\tests
  .\backend\.venv\Scripts\python.exe -m pytest backend\tests -v
  ```
- **Frontend Build & Tests**:
  ```powershell
  cd frontend
  npm run build
  npm test -- --run
  ```

---

## License & Notices
Licensed under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for open-source library and AI model attributions.
