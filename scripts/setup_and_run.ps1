param(
    [switch]$Train,
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== LeafGuard AI Setup & Launcher ===" -ForegroundColor Green

# 1. Check Python & Node
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python is not installed or not in PATH. Install Python 3.11+ from https://www.python.org/downloads/ and re-run."
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Error "Node.js / npm is not installed or not in PATH. Install Node.js LTS from https://nodejs.org/ and re-run."
}

# 2. Create virtual environment if missing
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "[1/4] Creating Python virtual environment (.venv)..."
    python -m venv (Join-Path $Root ".venv")
} else {
    Write-Host "[1/4] Found existing .venv."
}

# 3. Install Python dependencies
if ($Train) {
    Write-Host "[2/4] Installing full training & runtime dependencies..."
    & $VenvPython -m pip install -r (Join-Path $Root "requirements.txt")
} else {
    $hasDeps = & $VenvPython -c "import torch, torchvision, fastapi, uvicorn, PIL" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[2/4] Installing runtime dependencies..."
        & $VenvPython -m pip install -r (Join-Path $Root "requirements-runtime.txt")
    } else {
        Write-Host "[2/4] Runtime Python dependencies already installed."
    }
}

# 4. Build frontend if dist/ is missing
$FeDist = Join-Path $Root "frontend\dist\index.html"
if (-not (Test-Path $FeDist)) {
    Write-Host "[3/4] Installing frontend packages and building UI..."
    Push-Location (Join-Path $Root "frontend")
    npm install
    npm run build
    Pop-Location
} else {
    Write-Host "[3/4] Frontend build already exists (frontend/dist)."
}

# 5. Optional full ML pipeline or artifact check
$ArtifactPath = Join-Path $Root "artifacts\leafguard_mv3small.pt"
if ($Train) {
    Write-Host "[4/4] Running data preparation, training, calibration, and evaluation..."
    & $VenvPython -m ml.prepare_data
    & $VenvPython -m ml.train
    & $VenvPython -m ml.calibrate
    & $VenvPython -m ml.evaluate --device cpu
} elseif (-not (Test-Path $ArtifactPath)) {
    Write-Warning "Trained model artifact not found at artifacts/leafguard_mv3small.pt."
    Write-Host "If you received the source-only ZIP, either:"
    Write-Host "  1) Run this script with -Train:  .\scripts\setup_and_run.ps1 -Train"
    Write-Host "  2) Or train on Google Colab using notebooks/train_colab.ipynb and place the .pt file in artifacts/."
} else {
    Write-Host "[4/4] Found trained model artifact: artifacts/leafguard_mv3small.pt"
}

Write-Host ""
Write-Host "Starting LeafGuard AI at http://127.0.0.1:$Port (Press Ctrl+C to stop)" -ForegroundColor Cyan
& $VenvPython -m uvicorn backend.app.main:app --host 127.0.0.1 --port $Port
