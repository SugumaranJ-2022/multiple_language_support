# LinguaVoice AI - Windows PowerShell Setup Script
$ErrorActionPreference = "Stop"

Write-Host "=== LinguaVoice AI Setup (Windows) ===" -ForegroundColor Cyan

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example"
}

if (-not (Test-Path "backend\.venv")) {
    Write-Host "Creating Python virtual environment..."
    python -m venv backend\.venv
}

Write-Host "Installing backend dependencies..."
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -r backend\requirements-dev.txt

Write-Host "Installing frontend dependencies..."
Push-Location frontend
npm install
Pop-Location

Write-Host "Setup complete! Start backend with:" -ForegroundColor Green
Write-Host "  cd backend; .\.venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000"
Write-Host "Start frontend with:" -ForegroundColor Green
Write-Host "  cd frontend; npm run dev"
