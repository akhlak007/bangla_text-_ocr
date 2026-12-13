"""Command-line interface for local Bengali handwriting recognition."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from adaptive_bangla_htr.recognizer import BanglaHTR, RecognitionConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bangla-htr",
        description="Recognize Bengali handwriting with a selectable local OCR engine.",
    )
    parser.add_argument("image", type=Path, help="Path to a line or page image")
    parser.add_argument("--mode", choices=("line", "page"), default="page")
    parser.add_argument("--preset", default="auto", help="Preprocessing preset (default: auto)")
    parser.add_argument("--fast", action="store_true", help="Use the faster local decoding path")
    parser.add_argument(
        "--local-engine",
        choices=("orus", "bengali_word_ocr"),
        default="orus",
        help="Local OCR engine (default: orus)",
    )
    parser.add_argument("--weights-dir", type=Path, help="Directory containing Orus ONNX weights")
    parser.add_argument("--threads", type=int, default=4, help="Local inference threads")
    parser.add_argument("--json", action="store_true", help="Print the complete structured result")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    recognizer = BanglaHTR(
        RecognitionConfig(
            offline_mode=True,
            allow_cloud=False,
            preset=args.preset,
            weights_dir=args.weights_dir,
            threads=args.threads,
            local_engine=args.local_engine,
        )
    )
    result = recognizer.recognize(args.image, mode=args.mode, fast=args.fast)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["final_text_verbatim"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
