"""Regression tests for credential-gated external source setup."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from scripts.acquire_datasets import check_hf_dataset_info

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_hf_dataset_info_forwards_explicit_token(monkeypatch):
    captured: dict[str, str | None] = {}

    class _Info:
        gated = True
        private = False
        card_data = None
        siblings = []

    class _Api:
        def __init__(self, token=None):
            captured["token"] = token

        def dataset_info(self, repo_id):
            captured["repo_id"] = repo_id
            return _Info()

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    info = check_hf_dataset_info("owner/gated", token="hf_test_token")

    assert captured == {"token": "hf_test_token", "repo_id": "owner/gated"}
    assert info["accessible"] is True
    assert info["gated"] is True


def test_windows_setup_checks_every_native_command_exit_code():
    script = (PROJECT_ROOT / "scripts" / "setup_external_sources.ps1").read_text(encoding="utf-8")

    assert "function Invoke-CheckedNative" in script
    assert "if ($LASTEXITCODE -ne 0)" in script
    assert "Test-Path $GitXetExe" in script
    assert 'Invoke-CheckedNative -Command "winget"' in script
    assert 'Invoke-CheckedNative -Command "git-xet"' in script
    assert script.count('Invoke-CheckedNative -Command "git"') == 4
    assert script.count('Invoke-CheckedNative -Command ".\\.venv\\Scripts\\python.exe"') == 4
    assert "QuwsarOhi/bengali_word_ocr.git" in script
    assert "requirements-bengali-word-ocr.txt" in script


def test_nvidia_smoke_is_disabled_by_openrouter_only_policy():
    env = os.environ.copy()
    env["NVIDIA_API_KEY"] = ""
    completed = subprocess.run(
        [sys.executable, "scripts/smoke_nvidia.py"],
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert completed.returncode == 0
    assert "NVIDIA direct access is disabled" in completed.stdout


def test_openrouter_smoke_defaults_to_health_only_without_network():
    env = os.environ.copy()
    env["OPENROUTER_API_KEY"] = ""
    completed = subprocess.run(
        [sys.executable, "scripts/smoke_openrouter.py"],
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert completed.returncode == 0
    assert '"api_key_configured": false' in completed.stdout
    assert '"zero_data_retention_required": true' in completed.stdout
