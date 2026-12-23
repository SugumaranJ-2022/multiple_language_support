# LinguaVoice AI - Windows Production/Offline Startup Script
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
}

Write-Host "Starting LinguaVoice AI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process -FilePath ".\backend\.venv\Scripts\uvicorn.exe" `
    -ArgumentList "app.main:app --app-dir backend --host 127.0.0.1 --port 8000" `
    -NoNewWindow

Write-Host "Starting LinguaVoice AI Frontend preview/dev server..." -ForegroundColor Cyan
Push-Location frontend
if (Test-Path "dist") {
    npm run preview -- --host 127.0.0.1 --port 5173
} else {
    npm run dev
}
Pop-Location
