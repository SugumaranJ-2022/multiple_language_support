# AI Model Documentation

## Primary Engine: Faster-Whisper (CTranslate2)
LinguaVoice AI uses `faster-whisper` (`Systran/faster-whisper-*`) with CTranslate2 INT8 quantization on CPU and Float16 on CUDA GPU.

```mermaid
flowchart LR
    PCM["16kHz Mono Float32 Audio"] --> VAD["Silero VAD (min_silence=350ms, pad=200ms)"]
    VAD --> FW["Faster-Whisper (task='translate', multilingual=True, beam_size=5)"]
    FW --> Val["English Output Validator"]
    Val -->|Valid English| Norm["Text Normalizer & Overlap Deduplicator"]
    Val -->|Non-English Script / Romanized| Retry["Segment Reprocessing (beam_size=5)"]
    Retry -->|Valid| Norm
    Retry -->|Unreliable| Notice["Flag: Unable to reliably translate this speech segment."]
```

## Supported Model Tiers
| Mode | Model ID | Compute (CPU) | Approx. Size | Purpose |
|---|---|---|---|---|
| Lightweight | `base` | `int8` | ~145 MB | Low-resource devices |
| Balanced | `small` | `int8` | ~485 MB | Default laptop/CPU model |
| Accurate | `medium` | `int8` | ~1.53 GB | Improved translation quality |
| High Accuracy | `large-v3` | `int8` / `float16` | ~3.09 GB | Highest accuracy (GPU/high-RAM) |

## Optional Fallback Interface
`backend/app/services/fallback_translator.py` provides a modular, lazy-loaded interface for AI4Bharat IndicTrans2 (`eng_Latn`, `tam_Taml`, `tel_Telu`, `mal_Mlym`, `hin_Deva`) when local IndicTrans2 weights and `torch`/`transformers` are installed.
