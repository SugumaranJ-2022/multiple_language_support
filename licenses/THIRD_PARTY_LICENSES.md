# LinguaVoice AI — Third-Party Licenses & Attribution

Application License: **MIT License** (see `LICENSE`)
Version: **1.0.0-rc.1**

---

## Bundled AI Models & Weights

### 1. Meta NLLB-200 Distilled 600M (CTranslate2 INT8)
- **Model**: `facebook/nllb-200-distilled-600M` (quantized to INT8 CTranslate2)
- **License**: **Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)**
- **Redistribution & Usage Restriction**:
  - **NON-COMMERCIAL USE ONLY**: Under `CC-BY-NC-4.0`, NLLB-200 model weights may be used, shared, and adapted for **non-commercial** research, personal, and educational purposes with attribution. Commercial use requires separate licensing or replacing NLLB-200 with a commercially permissive translation model.
- **Attribution**: Costa-jussà et al., Meta AI, "No Language Left Behind: Scaling Human-Centered Machine Translation" (2022).

### 2. OpenAI Whisper (Tiny, Base, Small — CTranslate2 INT8)
- **Models**: `openai/whisper-tiny`, `openai/whisper-base`, `openai/whisper-small` (quantized to INT8 CTranslate2)
- **License**: **MIT License**
- **Redistribution**: Permitted for commercial and non-commercial use with copyright/license notice.

### 3. Silero VAD (bundled via `faster-whisper` ONNX asset)
- **License**: **MIT License**
- **Redistribution**: Permitted with copyright/license notice.

---

## Core Runtime Dependencies
- **Faster-Whisper** — MIT License
- **CTranslate2** — MIT License
- **Hugging Face Tokenizers** — Apache-2.0 License
- **ONNX Runtime** — MIT License
- **FastAPI / Starlette / Pydantic / Uvicorn** — MIT / BSD-3-Clause
- **SQLAlchemy** — MIT License
- **PyAV (`av`)** — BSD-3-Clause (bundles FFmpeg; verify LGPL/GPL build flags of wheel before commercial distribution)
- **NumPy** — BSD-3-Clause
- **ReportLab** — BSD License
- **python-docx** — MIT License
- **React / Vite / Tailwind CSS / Lucide** — MIT License
