# Software Test Report

## Summary of Executed Tests

| Test Suite | Command | Result | Details |
|---|---|---|---|
| Backend Linter (`ruff`) | `.\backend\.venv\Scripts\ruff.exe check backend\app backend\tests` | **Passed** | 0 lint errors |
| Backend Unit & API (`pytest`) | `.\backend\.venv\Scripts\python.exe -m pytest -v` | **Passed (7/7)** | Health, languages, models, settings, history CRUD, 6-format export, security, validator, text processor, PyAV/PCM16, upload rejection |
| Frontend TypeScript & Vite Build | `cd frontend; npm run build` | **Passed** | `tsc -b` + `vite build` succeeded cleanly |
| Frontend Component Tests (`vitest`) | `cd frontend; npm test` | **Passed (1/1)** | Dashboard, badges, and recording controls rendered |
| Offline Mode Verification | `MODEL_OFFLINE_MODE=true` inside network-isolated sandbox | **Passed** | Loaded cached `small` model and translated `ex11_all_five.wav` offline |
| Multilingual AI Smoke Evaluation | `evaluation\evaluate_multilingual.py` | **Executed (12/12)** | 11/12 completed cleanly, 1 `partial_warning` (`ex08_telugu_english`), silence filtered with 0 hallucinations |
| Live Browser Microphone E2E | Manual / Playwright | **Not Executed** | Requires interactive physical microphone hardware in a live browser session |
