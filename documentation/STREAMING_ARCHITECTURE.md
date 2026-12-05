# Streaming & Recording Architecture

## 1. WebSocket Communication Protocol (`/ws/translate`)

The frontend streams signed 16-bit little-endian mono PCM frames (16,000 Hz) via `AudioWorklet` (`/pcm-processor.js`) while sending/receiving JSON control and translation events.

```mermaid
sequenceDiagram
    participant C as React Client
    participant W as FastAPI WebSocket (/ws/translate)
    participant M as ModelManager / SpeechEngine

    C->>W: Connect WebSocket
    C->>W: {"type": "start_session", ...}
    W-->>C: {"type": "session_started", "session_id": "..."}
    W->>M: ensure_loaded()
    W-->>C: {"type": "model_ready", "model_name": "small", "device": "cpu"}
    loop Continuous Microphone Capture
        C->>W: Binary PCM16 Frame (100ms)
        alt Window Ready (e.g., 5s)
            W-->>C: {"type": "processing_status", "status": "processing"}
            W->>M: translate_audio(window + 1s overlap)
            M-->>W: English text + detected_languages
            W-->>C: {"type": "final_translation", "english_text": "..."}
            W-->>C: {"type": "language_detected", "detected_languages": [...]}
        end
    end
    C->>W: {"type": "stop"}
    W->>M: Flush remaining PCM buffer
    W-->>C: {"type": "session_completed", "english_text": "..."}
```

## 2. Recording State Machine

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> requesting_permission : Start Recording
    requesting_permission --> error : Permission Denied / No Mic
    requesting_permission --> connecting : Mic Granted
    connecting --> recording : Stream Ready / Fallback Active
    recording --> paused : Pause
    paused --> recording : Resume
    recording --> finalizing : Stop
    paused --> finalizing : Stop
    recording --> cancelled : Cancel
    paused --> cancelled : Cancel
    finalizing --> completed : Buffer Flushed
    completed --> idle : Reset
    cancelled --> idle : Reset
    error --> idle : Retry
```

## 3. Activity Diagram (Live Translation Flow)

```mermaid
flowchart TD
    Start(["Start"]) --> Perm["Request Microphone Permission"]
    Perm -->|Granted| Capture["Capture 16kHz PCM via AudioWorklet"]
    Perm -->|Denied| Err["Show Permission Error"]
    Capture --> Buffer["Buffer Audio on Backend"]
    Buffer --> Window{"Window >= 5s?"}
    Window -->|No| Capture
    Window -->|Yes| VAD["Apply Silero VAD & Translate to English"]
    VAD --> Val["Validate English Output & Deduplicate Overlap"]
    Val --> UI["Update Live English Transcript"]
    UI --> StopCheck{"User Pressed Stop?"}
    StopCheck -->|No| Capture
    StopCheck -->|Yes| Flush["Flush Remaining Buffer & Complete"]
    Flush --> End(["End"])
```
