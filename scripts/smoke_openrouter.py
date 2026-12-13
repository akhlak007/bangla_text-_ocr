"""Check OpenRouter OCR configuration and optionally run one local benchmark image."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engines.openrouter_vision import OpenRouterVisionEngine


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def default_sample() -> Path:
    manifest = (
        PROJECT_ROOT
        / "datasets"
        / "raw"
        / "rupomkhondaker__Bangla_OCR_Hand_writing"
        / "samples.jsonl"
    )
    if not manifest.exists():
        raise FileNotFoundError(f"Benchmark manifest not found: {manifest}")
    lines = manifest.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Benchmark manifest is empty: {manifest}")
    row = json.loads(lines[0])
    return PROJECT_ROOT / row["image_path"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send one non-sensitive sample to OpenRouter")
    parser.add_argument("--image", type=Path, help="Local image to use instead of the benchmark sample")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    engine = OpenRouterVisionEngine()
    health = engine.health_check()
    print(json.dumps(health, indent=2))
    if not args.live:
        return 0
    if not health["api_key_configured"]:
        print("OPENROUTER_API_KEY is missing from .env; live call was not attempted.", file=sys.stderr)
        return 2

    image_path = args.image or default_sample()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {image_path}")
    result = engine.recognize(image, allow_cloud=True, is_sensitive=False, offline_mode=False)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
