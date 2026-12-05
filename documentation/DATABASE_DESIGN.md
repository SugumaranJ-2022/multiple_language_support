# Database Design

LinguaVoice AI uses SQLite (`data/linguavoice.db`) via SQLAlchemy 2.x with foreign-key enforcement (`PRAGMA foreign_keys=ON`).

## Entity-Relationship Diagram

```mermaid
erDiagram
    TRANSLATION_SESSIONS ||--o{ TRANSLATION_SEGMENTS : contains
    TRANSLATION_SESSIONS {
        string id PK
        string title
        string source_type
        string detected_languages
        text original_english_text
        text edited_english_text
        string output_language
        float audio_duration_seconds
        float processing_time_ms
        string model_name
        string model_device
        string processing_status
        datetime created_at
        datetime updated_at
    }
    TRANSLATION_SEGMENTS {
        string id PK
        string session_id FK
        int segment_index
        float start_time
        float end_time
        string detected_language
        float language_probability
        text english_text
        boolean is_final
        string validation_status
        float processing_time_ms
        datetime created_at
    }
    APPLICATION_SETTINGS {
        int id PK
        string selected_model
        string preferred_device
        boolean auto_language_detection
        string language_override
        boolean noise_suppression
        boolean grammar_correction
        boolean vad_enabled
        float stream_window_seconds
        float stream_overlap_seconds
        boolean save_history
        boolean save_audio
        string theme
        datetime created_at
        datetime updated_at
    }
```
