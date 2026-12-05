# Software Requirements Specification (SRS)

## 1. Purpose & Scope
This SRS defines the complete architecture, interfaces, constraints, and acceptance criteria for **LinguaVoice AI**, a local-first multilingual speech recognition and English translation system.

## 2. System Interfaces
- **User Interface**: Responsive React 18 + TypeScript + Tailwind CSS SPA (`http://localhost:5173`) with Dashboard, Live Translator, Audio Upload, History, Settings, and About pages.
- **REST API**: FastAPI (`http://127.0.0.1:8000/api/*`) with OpenAPI/Swagger documentation at `/docs`.
- **WebSocket Interface**: `/ws/translate` supporting binary PCM16 frames and JSON control/result messages.
- **Database**: SQLite (`data/linguavoice.db`) accessed via SQLAlchemy 2.x.

## 3. Hardware & Software Environment
- **Minimum**: 4-core CPU, 8 GB RAM, 10 GB free disk, Windows 11 or Linux, Python 3.11+, Node.js LTS.
- **Recommended**: 8+ logical cores, 16 GB RAM, optional NVIDIA GPU with CUDA support.

## 4. Constraints
- Output language is strictly enforced as English (`OUTPUT_LANGUAGE=en`).
- No mandatory paid cloud APIs.
- All uploaded/temporary audio files are deleted after processing.
