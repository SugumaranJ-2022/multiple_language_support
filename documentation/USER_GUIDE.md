# User Guide & Use Cases

## Use Case Diagram

```mermaid
flowchart LR
    User(["User"])
    UC1(("Live Multilingual Speech Translation"))
    UC2(("Upload Audio File for Translation"))
    UC3(("Edit & Export English Transcript"))
    UC4(("Search & Manage History"))
    UC5(("Configure Model & Privacy Settings"))

    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4
    User --> UC5
```

## How to Use LinguaVoice AI

1. **Live Translation (Dashboard / Live Translator)**:
   - Select your microphone (or keep System Default) and click **Start Recording**.
   - Grant browser microphone permission when prompted.
   - Speak naturally in English, Tamil, Telugu, Malayalam, Hindi, or switch languages mid-sentence.
   - Use **Pause / Resume** to pause capture without losing your session, or **Stop & Finalize** to flush the remaining audio buffer.
2. **Audio File Upload**:
   - Navigate to **Audio Upload**, drag and drop a `.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, `.flac`, or `.aac` file, preview it, and click **Translate to English**.
3. **Edit & Export**:
   - Edit the generated English text directly in the editor (it clearly marks `User Edited` vs `AI Generated`).
   - Copy to clipboard, download as `TXT` or `SRT`, or save to **History** to export as `TXT`, `JSON`, `SRT`, `VTT`, `PDF`, or `DOCX`.
4. **Settings**:
   - Switch between Whisper `base`, `small`, `medium`, and `large-v3`, select CPU/GPU preference, tune streaming windows, or toggle history saving and light/dark/system themes.
