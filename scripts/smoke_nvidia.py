"""Check NVIDIA Nemotron Parse configuration and optionally run the public sample."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import httpx
import numpy as np
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engines.nvidia_nemotron import NvidiaNemotronEngine

DEFAULT_SAMPLE = "https://assets.ngc.nvidia.com/products/api-catalog/nemoretriever-parse/example_1.jpg"


def load_image(source: str) -> np.ndarray:
    if source.startswith(("https://", "http://")):
        response = httpx.get(source, timeout=45.0, follow_redirects=True)
        response.raise_for_status()
        image = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        image = cv2.imread(source, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {source}")
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send the public sample to NVIDIA")
    parser.add_argument("--image", default=DEFAULT_SAMPLE, help="Local image path or public URL")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    engine = NvidiaNemotronEngine()
    health = engine.health_check()
    print(json.dumps(health, indent=2))
    if not args.live:
        return 0
    if not health["api_key_configured"]:
        print("NVIDIA_API_KEY is missing from .env; live call was not attempted.", file=sys.stderr)
        return 2

    result = engine.recognize(
        load_image(args.image),
        allow_cloud=True,
        is_sensitive=False,
        offline_mode=False,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
