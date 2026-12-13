# Repeatable setup for local OCR engines and Hugging Face datasets.
$ErrorActionPreference = "Stop"

function Invoke-CheckedNative {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Command,
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]]$Arguments
    )
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Command $($Arguments -join ' ')"
    }
}

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:HF_HOME = Join-Path $Root ".cache\huggingface"
$env:HF_DATASETS_CACHE = Join-Path $env:HF_HOME "datasets"
$env:PIP_CACHE_DIR = Join-Path $Root ".cache\pip"
New-Item -ItemType Directory -Force -Path $env:HF_HOME, $env:HF_DATASETS_CACHE, $env:PIP_CACHE_DIR | Out-Null

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env. Add a replacement OPENROUTER_API_KEY and HF_TOKEN when available."
}

$GitXetDir = Join-Path $env:LOCALAPPDATA "Programs\Git-Xet"
$GitXetExe = Join-Path $GitXetDir "git-xet.exe"
if (Test-Path $GitXetExe) {
    $env:Path = "$GitXetDir;$env:Path"
} elseif (-not (Get-Command git-xet -ErrorAction SilentlyContinue)) {
    Write-Host "Installing Git Xet..."
    Invoke-CheckedNative -Command "winget" -Arguments @(
        "install", "--id", "HuggingFace.Git-Xet", "-e",
        "--accept-package-agreements", "--accept-source-agreements"
    )
    if (Test-Path $GitXetExe) {
        $env:Path = "$GitXetDir;$env:Path"
    }
}
if (-not (Get-Command git-xet -ErrorAction SilentlyContinue)) {
    throw "Git Xet installation completed but git-xet is not discoverable. Open a new terminal and rerun."
}
Invoke-CheckedNative -Command "git-xet" -Arguments @("install")

$OrusDir = Join-Path $Root "third_party\Orus-OCR-V0"
if (Test-Path (Join-Path $OrusDir ".git")) {
    Invoke-CheckedNative -Command "git" -Arguments @("-C", $OrusDir, "pull", "--ff-only")
} else {
    Invoke-CheckedNative -Command "git" -Arguments @(
        "clone", "--depth", "1", "https://github.com/MahirHamiAbrar/Orus-OCR-V0.git", $OrusDir
    )
}

$BengaliWordDir = Join-Path $Root "third_party\bengali_word_ocr"
if (Test-Path (Join-Path $BengaliWordDir ".git")) {
    Invoke-CheckedNative -Command "git" -Arguments @("-C", $BengaliWordDir, "pull", "--ff-only")
} else {
    Invoke-CheckedNative -Command "git" -Arguments @(
        "clone", "--depth", "1", "https://github.com/QuwsarOhi/bengali_word_ocr.git", $BengaliWordDir
    )
}

Invoke-CheckedNative -Command ".\.venv\Scripts\python.exe" -Arguments @(
    "-m", "pip", "install", "-r", "requirements-bengali-word-ocr.txt"
)
Invoke-CheckedNative -Command ".\.venv\Scripts\python.exe" -Arguments @("scripts\download_models.py")
Invoke-CheckedNative -Command ".\.venv\Scripts\python.exe" -Arguments @("scripts\acquire_datasets.py")
Invoke-CheckedNative -Command ".\.venv\Scripts\python.exe" -Arguments @("scripts\smoke_openrouter.py")

Write-Host "External-source setup finished, including selectable Bengali Word OCR. Gated sources require accepted terms plus HF_TOKEN in .env."
