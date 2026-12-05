# Security & Privacy Controls

## Security Measures
- **Filename & Path Safety**: `sanitize_filename` strips directory components and unsafe characters; temporary files use `tempfile.mkstemp`.
- **Upload Validation**: Validates extension (`.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, `.flac`, `.aac`), MIME prefix, max file size (`100 MB` default), and max duration (`1800s` default).
- **Safe Temp Cleanup**: Uploaded temporary audio files are always removed in `finally` blocks.
- **SQL Injection & XSS Prevention**: All database queries use SQLAlchemy ORM parameterized bindings; React renders transcripts as plain text (never `dangerouslySetInnerHTML`).
- **CORS & WebSocket Origin Validation**: Restricted to `ALLOWED_ORIGINS` (`http://localhost:5173` by default).
- **Safe Error Handling**: Global exception handler returns structured JSON errors without exposing stack traces or internal paths.

## Privacy-First Defaults
- Microphone recording requires explicit browser permission and displays a live recording indicator.
- `SAVE_HISTORY=false` and `SAVE_AUDIO=false` by default.
- Full voice transcripts are never logged in backend application logs.
- All speech recognition and translation runs locally with no mandatory third-party cloud APIs.
