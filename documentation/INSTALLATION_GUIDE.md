# Installation Guide

## Prerequisites
- Python 3.11+ (verified on Python 3.14.3)
- Node.js LTS (verified on v24.11.1) and npm
- 10+ GB free disk space (25+ GB recommended for larger Whisper models)

## Windows PowerShell Setup
```powershell
.\scripts\setup.ps1
```

## Linux / macOS Setup
```bash
bash scripts/setup.sh
```

## Manual Setup
1. Copy `.env.example` to `.env`.
2. Backend:
   ```powershell
   python -m venv backend\.venv
   .\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -r backend\requirements-dev.txt
   ```
3. Frontend:
   ```powershell
   cd frontend
   npm install
   ```

## Running the Application
- **Backend**: `cd backend; .\.venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000`
- **Frontend**: `cd frontend; npm run dev`
- Open `http://localhost:5173`.
