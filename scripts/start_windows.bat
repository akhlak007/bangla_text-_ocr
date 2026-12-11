@echo off
setlocal
cd /d "%~dp0.."

set "HF_HOME=%CD%\.cache\huggingface"
set "TORCH_HOME=%CD%\.cache\torch"
set "ORUS_WEIGHTS=%CD%\models\orus"
set "TMP=%CD%\.tmp"
set "TEMP=%CD%\.tmp"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run: powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
    exit /b 1
)

echo Starting Adaptive Hybrid Bangla HTR API + Dashboard at http://127.0.0.1:8000 ...
echo Swagger API docs available at http://127.0.0.1:8000/docs
".venv\Scripts\python.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
