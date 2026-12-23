$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ReleaseRoot = Join-Path $RootDir "release"
$StageDir = Join-Path $ReleaseRoot "LinguaVoice-AI"
$PortableStageDir = Join-Path $ReleaseRoot "LinguaVoice-AI-Portable"
$Version = "1.0.0-rc.1"

Write-Host "=== LinguaVoice AI v$Version Release Build ===" -ForegroundColor Cyan

# 1. Build Frontend Production Assets
Write-Host "[1/6] Building frontend production bundle..." -ForegroundColor Yellow
Push-Location (Join-Path $RootDir "frontend")
npm run build
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "Frontend build failed." }
Pop-Location

# 2. Build PyInstaller onedir executable
Write-Host "[2/6] Building LinguaVoiceAI.exe with PyInstaller..." -ForegroundColor Yellow
$PyInstaller = Join-Path $RootDir ".build-venv\Scripts\pyinstaller.exe"
if (-not (Test-Path $PyInstaller)) {
    throw "PyInstaller not found at $PyInstaller"
}
$BuildWork = Join-Path $RootDir "build\pyinstaller"
$BuildDist = Join-Path $RootDir "build\dist"
if (Test-Path $BuildWork) { Remove-Item -Recurse -Force $BuildWork }
if (Test-Path $BuildDist) { Remove-Item -Recurse -Force $BuildDist }

& $PyInstaller `
    --noconfirm `
    --clean `
    --onedir `
    --windowed `
    --name "LinguaVoiceAI" `
    --icon (Join-Path $RootDir "scripts\LinguaVoiceAI.ico") `
    --paths (Join-Path $RootDir "backend") `
    --distpath $BuildDist `
    --workpath $BuildWork `
    --specpath (Join-Path $RootDir "build") `
    --collect-all "faster_whisper" `
    --collect-all "ctranslate2" `
    --collect-all "tokenizers" `
    --collect-all "onnxruntime" `
    --hidden-import "uvicorn.logging" `
    --hidden-import "uvicorn.loops" `
    --hidden-import "uvicorn.loops.auto" `
    --hidden-import "uvicorn.protocols" `
    --hidden-import "uvicorn.protocols.http" `
    --hidden-import "uvicorn.protocols.http.auto" `
    --hidden-import "uvicorn.protocols.websockets" `
    --hidden-import "uvicorn.protocols.websockets.auto" `
    --hidden-import "uvicorn.lifespan" `
    --hidden-import "uvicorn.lifespan.on" `
    --hidden-import "app.main" `
    --exclude-module "torch" `
    --exclude-module "transformers" `
    --exclude-module "sentencepiece" `
    --exclude-module "pytest" `
    --exclude-module "pandas" `
    --exclude-module "sphinx" `
    (Join-Path $RootDir "backend\desktop_launcher.py")

if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }

# 3. Assemble Clean Release Staging Directory
Write-Host "[3/6] Assembling clean release directory: $StageDir" -ForegroundColor Yellow
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

Copy-Item -Recurse -Force (Join-Path $BuildDist "LinguaVoiceAI\*") $StageDir

# Frontend dist
$StageFrontendDist = Join-Path $StageDir "frontend\dist"
New-Item -ItemType Directory -Force -Path $StageFrontendDist | Out-Null
Copy-Item -Recurse -Force (Join-Path $RootDir "frontend\dist\*") $StageFrontendDist

# Config & Icon
$StageConfig = Join-Path $StageDir "config"
New-Item -ItemType Directory -Force -Path $StageConfig | Out-Null
Copy-Item -Force (Join-Path $RootDir ".env.example") (Join-Path $StageConfig ".env")
Copy-Item -Force (Join-Path $RootDir "scripts\LinguaVoiceAI.ico") (Join-Path $StageConfig "LinguaVoiceAI.ico")

# Licenses & Manifest
$StageLicenses = Join-Path $StageDir "licenses"
New-Item -ItemType Directory -Force -Path $StageLicenses | Out-Null
Copy-Item -Force (Join-Path $RootDir "LICENSE") (Join-Path $StageLicenses "LICENSE.txt")
Copy-Item -Force (Join-Path $RootDir "licenses\THIRD_PARTY_LICENSES.md") (Join-Path $StageLicenses "THIRD_PARTY_LICENSES.md")
Copy-Item -Force (Join-Path $RootDir "backend\requirements-prod.txt") (Join-Path $StageDir "requirements-prod.txt")
Copy-Item -Force (Join-Path $RootDir "MANUAL_VALIDATION_CHECKLIST.md") (Join-Path $StageDir "MANUAL_VALIDATION_CHECKLIST.md")

# Active INT8 Models ONLY
$StageModels = Join-Path $StageDir "models"
New-Item -ItemType Directory -Force -Path $StageModels | Out-Null
foreach ($m in @("whisper-tiny-int8", "whisper-base-int8", "whisper-small-int8", "nllb-200-int8")) {
    $src = Join-Path $RootDir "models\$m"
    $dst = Join-Path $StageModels $m
    if (-not (Test-Path $src)) { throw "Required model directory missing: $src" }
    Copy-Item -Recurse -Force $src $dst
}

# Copy NLLB tokenizer files (without the 2.46 GB FP32 model weights) if not already in nllb-200-int8
$NllbSnap = Get-ChildItem -Path (Join-Path $RootDir "models\nllb\models--facebook--nllb-200-distilled-600M\snapshots") -Directory -ErrorAction SilentlyContinue |
    Where-Object { Test-Path (Join-Path $_.FullName "tokenizer.json") } |
    Select-Object -First 1
if ($NllbSnap) {
    foreach ($tf in @("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model")) {
        $tfPath = Join-Path $NllbSnap.FullName $tf
        $dstPath = Join-Path $StageModels "nllb-200-int8\$tf"
        if ((Test-Path $tfPath) -and (-not (Test-Path $dstPath))) {
            Copy-Item -Force $tfPath $dstPath
        }
    }
}

# Pre-package validation: fail immediately if any required offline model weight or tokenizer is missing/empty
$RequiredAssets = @(
    @{ Rel = "whisper-tiny-int8\model.bin"; MinBytes = 1048576 },
    @{ Rel = "whisper-tiny-int8\tokenizer.json"; MinBytes = 102400 },
    @{ Rel = "whisper-base-int8\model.bin"; MinBytes = 1048576 },
    @{ Rel = "whisper-base-int8\tokenizer.json"; MinBytes = 102400 },
    @{ Rel = "whisper-small-int8\model.bin"; MinBytes = 1048576 },
    @{ Rel = "whisper-small-int8\tokenizer.json"; MinBytes = 102400 },
    @{ Rel = "nllb-200-int8\model.bin"; MinBytes = 1048576 },
    @{ Rel = "nllb-200-int8\tokenizer.json"; MinBytes = 102400 },
    @{ Rel = "nllb-200-int8\shared_vocabulary.json"; MinBytes = 102400 },
    @{ Rel = "nllb-200-int8\config.json"; MinBytes = 10 }
)
foreach ($asset in $RequiredAssets) {
    $p = Join-Path $StageModels $asset.Rel
    if (-not (Test-Path $p)) {
        throw "PRE-PACKAGE VALIDATION FAILED: Missing required model asset: $p"
    }
    $len = (Get-Item $p).Length
    if ($len -lt $asset.MinBytes) {
        throw "PRE-PACKAGE VALIDATION FAILED: Asset too small ($len bytes): $p"
    }
}
Write-Host "  Pre-package model & tokenizer validation passed." -ForegroundColor Green

# 4. Create Portable ZIP (with .portable marker so user data stays inside portable folder)
Write-Host "[4/6] Creating Portable ZIP..." -ForegroundColor Yellow
$PortableZip = Join-Path $ReleaseRoot "LinguaVoiceAI-Portable-$Version.zip"
if (Test-Path $PortableZip) { Remove-Item -Force $PortableZip }
$PortableMarker = Join-Path $StageDir ".portable"
New-Item -ItemType File -Force -Path $PortableMarker | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($StageDir, $PortableZip, [System.IO.Compression.CompressionLevel]::Optimal, $true)
Remove-Item -Force $PortableMarker

# 5. Build Windows Installer via Inno Setup
Write-Host "[5/6] Building Windows Installer with Inno Setup..." -ForegroundColor Yellow
$IsccCandidates = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
    "${env:LOCALAPPDATA}\Programs\Inno Setup 6\ISCC.exe"
)
$Iscc = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Iscc) {
    Write-Warning "Inno Setup ISCC.exe not found; skipping installer build."
} else {
    & $Iscc (Join-Path $RootDir "scripts\LinguaVoiceAI.iss")
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }
}

# 6. Report Sizes
Write-Host "[6/6] Build Summary:" -ForegroundColor Green
$StageSizeMB = [math]::Round(((Get-ChildItem -Recurse -File $StageDir | Measure-Object -Property Length -Sum).Sum / 1MB), 2)
Write-Host "  Staged App ($StageDir): $StageSizeMB MB"
if (Test-Path $PortableZip) {
    $ZipSizeMB = [math]::Round(((Get-Item $PortableZip).Length / 1MB), 2)
    Write-Host "  Portable ZIP ($PortableZip): $ZipSizeMB MB"
}
$InstallerExe = Join-Path $ReleaseRoot "LinguaVoiceAI-Setup-$Version.exe"
if (Test-Path $InstallerExe) {
    $InstSizeMB = [math]::Round(((Get-Item $InstallerExe).Length / 1MB), 2)
    Write-Host "  Installer EXE ($InstallerExe): $InstSizeMB MB"
}
