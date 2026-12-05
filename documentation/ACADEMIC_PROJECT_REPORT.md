# LinguaVoice AI: AI-Powered Real-Time Multilingual Speech Recognition and English Translation System
## Academic Project Report

### 1. Title Page
- **Project Title**: LinguaVoice AI — AI-Powered Real-Time Multilingual Speech Recognition and English Translation System
- **Category**: Artificial Intelligence, Natural Language Processing, Automatic Speech Recognition, Full-Stack Web Engineering
- **Execution Environment**: Local CPU (`int8`) / Optional NVIDIA CUDA GPU (`float16`), Windows 11 / Linux

### 2. Abstract
See [PROJECT_ABSTRACT.md](PROJECT_ABSTRACT.md).

### 3. Introduction & Problem Statement
Multilingual speakers frequently switch between English and regional Indian languages (Tamil, Telugu, Malayalam, Hindi) within a single conversation. LinguaVoice AI eliminates manual language switching and produces semantic English text rather than transliteration, operating locally without mandatory paid APIs. See [PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md).

### 4. Objectives & Scope
- Support English, Tamil, Telugu, Malayalam, Hindi, and mixed-language speech input.
- Enforce English-only semantic output with validation.
- Provide live microphone streaming (`/ws/translate`) and batch audio file upload (`/api/upload`).
- Offer local SQLite history, transcript editing, and multi-format export (`TXT`, `JSON`, `SRT`, `VTT`, `PDF`, `DOCX`).

### 5. System Requirements & Architecture
- **Hardware & Software**: Verified on Windows 11 (8 logical CPUs), Python 3.14.3, Node.js v24.11.1. See [REQUIREMENTS.md](REQUIREMENTS.md) and [SRS.md](SRS.md).
- **Architecture & Diagrams**: 12-layer modular architecture with Mermaid System Architecture, DFD Level 0/1, Component, Class, Sequence, State, Activity, ER, and Use Case diagrams in [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [STREAMING_ARCHITECTURE.md](STREAMING_ARCHITECTURE.md), [DATABASE_DESIGN.md](DATABASE_DESIGN.md), and [USER_GUIDE.md](USER_GUIDE.md).

### 6. AI Methodology & Audio Processing
- **Primary Engine**: Faster-Whisper (`Systran/faster-whisper-small`, CTranslate2 INT8) with `task="translate"`, `multilingual=True`, `beam_size=5`, and Silero VAD. See [AI_MODEL_DOCUMENTATION.md](AI_MODEL_DOCUMENTATION.md).
- **Audio Preprocessing**: PyAV decoding to 16 kHz mono `float32` PCM, RMS silence detection, clipping check, and gentle gain normalization. See [AUDIO_PROCESSING.md](AUDIO_PROCESSING.md).
- **Code-Switching & Validation**: Speech-region segmentation, 5s/1s sliding window deduplication, and Indic-script/Romanization validation. See [MIXED_LANGUAGE_PROCESSING.md](MIXED_LANGUAGE_PROCESSING.md).

### 7. Implementation, Testing & Evaluation
- **Automated Tests**: Ruff (0 errors), Backend Pytest (7/7 passed), Frontend TypeScript/Vite build (passed), Vitest (1/1 passed), Offline sandbox verification (passed). See [TEST_REPORT.md](TEST_REPORT.md).
- **Multilingual Evaluation**: Tested across 12 real spoken audio scenarios (English, Tamil, Telugu, Malayalam, Hindi, 6 code-switched scenarios, and silence). Achieved RTF down to `0.619` on 12.55s 5-language audio (`ex11_all_five`). See [EVALUATION_REPORT.md](EVALUATION_REPORT.md) and [PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md).

### 8. Security, Privacy, Limitations & Future Work
- Privacy-first defaults (`SAVE_HISTORY=false`, `SAVE_AUDIO=false`), strict file/MIME validation, and automatic temp cleanup. See [SECURITY_AND_PRIVACY.md](SECURITY_AND_PRIVACY.md).
- Known limitations and future roadmap (IndicTrans2 bundling, speaker diarization, PWA) are documented in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) and [FUTURE_ENHANCEMENTS.md](FUTURE_ENHANCEMENTS.md).

### 9. Conclusion & References
LinguaVoice AI demonstrates that local, privacy-preserving, near-real-time multilingual speech-to-English translation is practical on standard CPU hardware.
- OpenAI Whisper: https://github.com/openai/whisper
- Faster-Whisper: https://github.com/SYSTRAN/faster-whisper
- AI4Bharat IndicTrans2: https://github.com/AI4Bharat/IndicTrans2
- Silero VAD: https://github.com/snakers4/silero-vad
- FastAPI: https://fastapi.tiangolo.com/ | React: https://react.dev/ | Vite: https://vite.dev/ | Tailwind CSS: https://tailwindcss.com/
