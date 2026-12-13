"""Build the Bengali character vocabulary used by QuwsarOhi/bengali_word_ocr.

The upstream CTC recognizer (DenseNet121 + BiGRU) was trained with a
``StringLookup`` vocabulary of ``sorted(unique_characters)`` from the word-level
BanglaWriting labels, plus a trailing CTC blank class.  The vocabulary was not
shipped with the model, so we reconstruct it from the local BanglaWriting word
annotations and persist it as JSON for reproducible inference.

The decoder maps output class ``i`` -> ``charset[i]`` and treats class
``len(charset)`` as the CTC blank.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONVERTED = PROJECT_ROOT / "datasets" / "raw" / "banglawriting" / "extracted" / "converted"
DEFAULT_OUT = PROJECT_ROOT / "models" / "bengali_word_ocr" / "charset.json"

# Fallback recovered and validated against held-out BanglaWriting words:
# Bengali letters + danda (U+0964) + Bengali digits, code-point sorted.
FALLBACK = "।ঁংঃঅআইঈউঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহািীুূৃেৈোৌ্ৎড়ঢ়য়০১২৩৪৫৬৭৮৯"


def _is_bengali_letter(ch: str) -> bool:
    cp = ord(ch)
    return 0x980 <= cp <= 0x9FF and not (0x9E6 <= cp <= 0x9EF) and cp not in (0x964, 0x965)


def build_charset(converted_dir: Path, *, allow_fallback: bool = False) -> list[str]:
    letters: set[int] = set()
    for path in glob.glob(str(converted_dir / "*.json")):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for shape in data.get("shapes", []):
            for ch in shape.get("label", ""):
                if _is_bengali_letter(ch):
                    letters.add(ord(ch))
    if not letters:
        if allow_fallback:
            return list(FALLBACK)
        raise RuntimeError(
            f"No usable BanglaWriting annotations were found under {converted_dir}. "
            "Pass --allow-fallback only when intentionally using the audited fallback vocabulary."
        )
    codes = sorted(letters | {0x964} | set(range(0x9E6, 0x9F0)))
    return [chr(c) for c in codes]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build bengali_word_ocr character vocabulary.")
    parser.add_argument("--converted-dir", type=Path, default=DEFAULT_CONVERTED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--allow-fallback", action="store_true")
    args = parser.parse_args()

    charset = build_charset(args.converted_dir, allow_fallback=args.allow_fallback)
    payload = {
        "source": "QuwsarOhi/bengali_word_ocr (DenseNet121+GRU, BanglaWriting)",
        "blank_index": len(charset),
        "size": len(charset),
        "charset": charset,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    joined = "".join(charset)
    print(f"Wrote {args.out} with {len(charset)} characters")
    print(joined)


if __name__ == "__main__":
    main()
