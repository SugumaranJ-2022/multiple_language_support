# Troubleshooting Guide

- **Microphone permission denied**: Click the lock/site-settings icon in the browser address bar for `http://localhost:5173` and allow Microphone access.
- **No microphone detected**: Connect a microphone or check OS privacy settings for microphone access.
- **Model must be downloaded before offline use**: Set `MODEL_OFFLINE_MODE=false` temporarily and load the model from Settings while online so weights are cached in `./models/`.
- **Slow inference on CPU**: Switch to Whisper `base` or `small` in Settings, or enable CUDA GPU if an NVIDIA GPU is available.
- **Unsupported audio format**: Convert the file to `.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, `.flac`, or `.aac`.
