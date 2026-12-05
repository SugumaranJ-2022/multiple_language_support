# REST & WebSocket API Documentation

Interactive Swagger UI is available at `http://127.0.0.1:8000/docs`.

## REST Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service health check and enforced `output_language: "en"` |
| `GET` | `/api/ready` | AI model readiness check |
| `GET` | `/api/languages` | Supported input languages and auto-detect status |
| `GET` | `/api/models` | Available Whisper models (`base`, `small`, `medium`, `large-v3`), CUDA status, cached models |
| `GET` | `/api/model/status` | Current loaded model, device, compute type, load time |
| `POST` | `/api/model/load` | Load or switch Whisper model (`model_name`, `preferred_device`) |
| `POST` | `/api/translate` | Translate recorded microphone audio blob |
| `POST` | `/api/upload` | Translate uploaded audio file (WAV, MP3, M4A, WebM, OGG, FLAC, AAC) |
| `GET` | `/api/history` | List saved sessions with `search`, `language`, `model`, `date_from`, `date_to`, `limit`, `offset` |
| `POST` | `/api/history` | Save a translation session |
| `GET` | `/api/history/{id}` | Retrieve a single session with segments |
| `PATCH` | `/api/history/{id}` | Update session title or `edited_english_text` |
| `DELETE` | `/api/history/{id}` | Delete a single session |
| `DELETE` | `/api/history?confirm=true` | Clear all saved history |
| `GET` | `/api/export/{id}?format=...` | Export session as `txt`, `json`, `srt`, `vtt`, `pdf`, or `docx` |
| `GET` | `/api/settings` | Retrieve persisted application settings |
| `PUT` | `/api/settings` | Update application settings |

## WebSocket Endpoint: `/ws/translate`
- **Client JSON messages**: `start_session`, `pause`, `resume`, `stop`, `cancel`, `ping`
- **Client Binary messages**: Signed 16-bit LE mono PCM at 16,000 Hz
- **Server JSON messages**: `session_started`, `model_loading`, `model_ready`, `processing_status`, `partial_translation`, `final_translation`, `language_detected`, `session_completed`, `session_cancelled`, `pong`, `error`
