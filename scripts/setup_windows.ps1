# One-click Windows setup script for Adaptive Hybrid Bangla HTR System
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:PIP_CACHE_DIR = Join-Path $Root ".cache\pip"
$env:HF_HOME = Join-Path $Root ".cache\huggingface"
$env:TORCH_HOME = Join-Path $Root ".cache\torch"
$env:TMP = Join-Path $Root ".tmp"
$env:TEMP = Join-Path $Root ".tmp"

New-Item -ItemType Directory -Force -Path $env:PIP_CACHE_DIR, $env:HF_HOME, $env:TORCH_HOME, $env:TMP | Out-Null

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating isolated Python virtual environment in .venv..."
    python -m venv .venv
}

Write-Host "Installing PyTorch CPU..."
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

Write-Host "Installing core runtime dependencies..."
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "Downloading Orus-OCR and Indra line detector weights..."
.\.venv\Scripts\python.exe scripts\download_models.py

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example (edit optional API keys before enabling cloud fallback)."
}

Write-Host "Setup complete. Run scripts\start_windows.bat to start the API + Dashboard."
