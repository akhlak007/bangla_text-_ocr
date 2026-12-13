"""Run the QuwsarOhi/bengali_word_ocr recognizer on an image and print Bangla text.

Examples:
    python scripts/run_bengali_word_ocr.py path/to/word.png --mode word
    python scripts/run_bengali_word_ocr.py path/to/line.png --mode line --json
    python scripts/run_bengali_word_ocr.py path/to/page.jpg --mode page
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from engines.bengali_word_ocr_engine import BengaliWordOCREngine


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def load_image(path: Path):
    import cv2

    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {path}")
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description="Bengali word OCR (bengali_word_ocr / DenseNet121+GRU).")
    parser.add_argument("image", type=Path, help="Path to the input image")
    parser.add_argument(
        "--mode",
        choices=["word", "line", "page", "auto"],
        default="auto",
        help="word: single cropped word; line: one text line; page/auto: segment lines and words",
    )
    parser.add_argument("--json", action="store_true", help="Emit full JSON result")
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--vocab", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    if not args.image.exists():
        raise SystemExit(f"Image not found: {args.image}")

    engine = BengaliWordOCREngine(
        weights_dir=args.weights_dir,
        vocab_path=args.vocab,
        threads=args.threads,
    )
    image = load_image(args.image)
    result = engine.recognize(image, mode=args.mode)

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(result.text_verbatim)
        print(
            f"\n[engine={result.engine} mode={args.mode} words={len(result.lines)} "
            f"mean_conf={result.mean_confidence} latency_ms={result.latency_ms.get('total')}]",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
