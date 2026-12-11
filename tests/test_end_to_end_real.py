"""End-to-end API check using the actual downloaded local OCR assets."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from engines.orus_engine import OrusOCREngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.local_model
def test_real_local_model_through_rest_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = OrusOCREngine()
    if not engine.weights_status()["offline_ready"]:
        pytest.skip("Public Orus local weights are not available.")

    manifest = (
        PROJECT_ROOT
        / "datasets"
        / "raw"
        / "rupomkhondaker__Bangla_OCR_Hand_writing"
        / "samples.jsonl"
    )
    if not manifest.exists():
        pytest.skip("Held-out local benchmark samples are not available.")

    sample = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    image_path = PROJECT_ROOT / sample["image_path"]
    monkeypatch.setenv("OFFLINE_MODE", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    client = TestClient(create_app(db_path=tmp_path / "real_api.db"))
    with image_path.open("rb") as image_file:
        response = client.post(
            "/ocr",
            files={"file": (image_path.name, image_file, "image/png")},
            data={"mode": "line", "allow_cloud": "false", "is_sensitive": "true"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["final_text_verbatim"].strip()
    assert payload["chosen_source"].startswith("local:")
    assert payload["routing"]["offline_mode"] is True
    assert payload["routing"]["cloud_attempted"] is False
    assert payload["provenance"]["local_primary"]["model_version"]
