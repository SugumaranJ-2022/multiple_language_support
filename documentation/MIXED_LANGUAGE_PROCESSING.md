# Mixed-Language & Code-Switching Processing

LinguaVoice AI is designed for speakers who switch between English, Tamil, Telugu, Malayalam, and Hindi within a single sentence or across sentences:

1. **No Session Language Locking**: `language=None` and `multilingual=True` are passed to `model.transcribe(..., task="translate")` so each speech region is decoded independently without locking to the first detected language.
2. **Speech-Region Segmentation**: Silero VAD (`min_silence_duration_ms=350`, `speech_pad_ms=200`) segments natural pauses rather than splitting word-by-word, preserving grammatical context.
3. **Overlapping Streaming Windows**: Real-time streaming uses a configurable 5-second window with 1-second overlap (`STREAM_WINDOW_SECONDS=5`, `STREAM_OVERLAP_SECONDS=1`) and longest-common-boundary word deduplication (`deduplicate_overlap`).
4. **English-Only Validation**: `english_validator.py` checks for Tamil (`\u0B80-\u0BFF`), Telugu (`\u0C00-\u0C7F`), Malayalam (`\u0D00-\u0D7F`), Devanagari (`\u0900-\u097F`), unexpected non-Latin scripts, and common Romanized non-English particles. Failing segments are retried on their exact audio slice and clearly flagged if they still cannot be reliably translated.
